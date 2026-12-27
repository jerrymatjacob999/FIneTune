# Airline order model on ONE Order change-log data

This guide covers training on orders stored as **version-by-version change logs**
(`changeGroup[].changeOperationGroup[]`: version 1 = `CREATE` with the full order, later
versions = `MODIFY` with the changed entities as `new`/`old`) and labelled with a
**servicing scenario** (what went wrong, or a no-fault control). This is the format of
`synthetic_order_histories_1000` (820 failure orders in 41 scenarios plus 180 controls in 15
near-miss patterns).

## What the model learns

| category | tasks | answers come from |
|---|---|---|
| **diag** | `diag_outcome`: failure or no fault, category, scenario id and name<br>`diag_summary`: write the booking and incident summary | `order_index.csv` labels and `orderSummary` |
| **oo** (structure) | passengers, itinerary incl. cancelled segments, an order item and its service items, a passenger's services, tickets and coupons, payments and balances, fare rules of a fare component | the reconstructed order |
| **ver** (history) | per-version log, exact field changes in a version, status of an entity after version N, status history of an entity | diffs between reconstructed versions |
| **svc** (servicing) | impact of cancelling a segment (live service items, order items, passengers, tickets); which item, passenger and product a service item belongs to | the reconstructed order |

Every structure and history answer is computed by code from the order, so labels are
exact. The diagnosis answers are your labels.

## How the order is shown to the model

The raw files are large (median 58 KB, about 20k tokens), so each order is rendered
compactly, about 5× smaller (median about 4k tokens). See
`examples/oneorder/rendered_order.txt`:

```
ORDER TEST_ORD_1 | owner AX | point of sale IN | created ... via WEB by web | current version 3 | locked False

CURRENT STATE (after version 3):
{"individuals":[{"id":"IND1","individualTypeCode":"ADT",...}],"products":[...],"orderItems":[{"id":"OI1",
 "orderItemStatus":"CANCELLED","serviceItems":[{"id":"SI1","refs":["IND1","PRD2"],"serviceStatus":"CANCELLED"},...]}],...}

CHANGE HISTORY:
v1 2026-05-01T10:00:00.000Z CREATE
v2 2026-05-20T09:00:00.000Z MODIFY
  PRD2.attributeExtensions.cancelledInd: - -> true
  OI1.orderItemStatus: ACTIVE -> CANCELLED
  TKT1.ticketStatus: ISSUED -> REFUND_PENDING
  note NOTE1 [OPERATIONAL] 2026-05-20T09:00:00.000Z agent-a: AX100 cancelled. ...
v3 ...
  + SI3 added to OI1
```

- The **current state** is the latest version, with every delta merged in by `entityId`.
- Entities get **typed ids** (IND, CON, PRD, OI, SI, RUL, FC, BAL, TKT, PAY, NOTE), and
  `relationships` become `refs` lists of those ids.
- Your field names are kept. Only empty values and bookkeeping fields (`entityType`,
  `version`, `productCatalogVersion`, `createdBy`, `modifiedBy`) are dropped.
- The **change history** lists, for each version, the entities added, each changed field
  (`old -> new`) and the notes written in that version.
- `orderSummary` and the scenario label are **never** shown to the model.

At inference, render production orders with the same function:
`finetune.airline.oneorder.render(raw)`, with `SYSTEM_PROMPT` from
`finetune.airline.oneorder_tasks`.

## Steps

```bash
# 1. Unpack your data (git-ignored): data/raw/order_histories_1000/{orders/, order_index.csv}

# 2. Build the dataset
airline-build-oneorder --input data/raw/order_histories_1000 --out data/oneorder

# 3. Train (A100/H100/L40S class GPU; see the config for 24 GB settings)
finetune-train --config configs/airline-oneorder-7b-qlora.yaml

# 4. Evaluate on the held-out orders: diagnosis first (97 questions, quick), then everything
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/oneorder-7b/final \
  --data data/oneorder/test.jsonl --tasks diag_outcome --out outputs/oneorder-7b/eval_diag
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/oneorder-7b/final \
  --data data/oneorder/test.jsonl --out outputs/oneorder-7b/eval_all
```

Run step 4 without `--adapter` first to get the base model's baseline.

### What the builder produces

| file | contents |
|---|---|
| `train.jsonl` | 806 orders × 2 variants = about 1,620 **multi-turn conversations**: the order once, then about 15 question/answer turns in random order. The loss covers every assistant turn, so the long order is paid for once per conversation. About 10M tokens per epoch. |
| `val.jsonl` | 97 held-out orders, same format (eval loss during training) |
| `test.jsonl` | 97 held-out orders × about 15 tasks = 1,453 **single-question** records for `airline-eval` |
| `split_orders.json` | which file went into which split |
| `stats.json` | lengths, token estimates, turns per task, stripped fields |

The split is **stratified by scenario**: every scenario has 16 training, 2 validation and
2 test orders (controls: 10 / 1 / 1). With only 2 test orders per scenario, per-scenario
accuracy is noisy. Read the overall and per-category numbers instead.

The written summary always comes **after** the diagnosis in a conversation, because the
summary reveals the answer.

`airline-eval` reports `valid`, `exact` and `f1` per task and category. For
`diag_outcome` it also reports **outcome, category and scenario accuracy** separately.

## Important: generator fingerprints in this dataset

Many `attributeExtensions` fields exist **in only one scenario**: 97 of the 146 keys. For
example, `transitDocumentCheckPerformedInd` appears only in H4 and `retryCount` only in
G1. A model can learn "this field is present → scenario H4" without understanding the
order. Real orders won't carry those exact fields, so that skill won't transfer.

I measured this. A simple nearest-neighbour rule that looks only at **which extension keys
an order contains** (no values, no notes, no statuses) gets the scenario right for **76 of
97** test orders (78%; chance is about 2%). After removing the single-scenario keys it
still gets **49 of 97** (51%), because the shared keys carry legitimate signal too.

So a high `scenario_id_accuracy` on this test set does not by itself show that the model
can diagnose real orders. To measure how much the model relies on these fields:

```bash
airline-build-oneorder --input data/raw/order_histories_1000 --out data/oneorder_stripped --strip-scenario-markers
finetune-train --config configs/airline-oneorder-7b-qlora.yaml \
  --set data.train_file=data/oneorder_stripped/train.jsonl data.eval_file=data/oneorder_stripped/val.jsonl \
        training.output_dir=outputs/oneorder-7b-stripped
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/oneorder-7b-stripped/final \
  --data data/oneorder_stripped/test.jsonl --tasks diag_outcome --out outputs/oneorder-7b-stripped/eval_diag
```

`--strip-scenario-markers` removes every extension key that occurs in only one training
scenario, both from the current state and from the change history. Some of those keys are
meaningful order data (`committedByDate`, `businessDaysElapsed`, `bookedCabinCode`), so
stripping also removes real evidence. It's an experiment for comparison, not a fix.

- If accuracy holds up on the stripped data, the model is reading statuses, timestamps,
  amounts and notes.
- If it collapses, it was mostly matching fields.

Either way, the best check is a set of **real orders labelled by your team**, even 50–100
of them.

## Privacy

Even though this data is synthetic, the builder pseudonymizes by default, so the same
pipeline is safe for real orders. It covers individuals' names, contact names (including
contacts who aren't travelling), e-mails, phones, profile ids, loyalty numbers, travel
document numbers, ticket numbers and authorization codes. Replacements apply everywhere:
the JSON, the notes and the summaries, consistently within each order. Any other e-mail,
phone or card-like number is redacted. Order ids, flight numbers, airports and staff user
ids are kept.

## Cost and context length

- Conversations are about 6k tokens at the median and at most about 12k (estimated at 3
  characters per token). `max_length: 12288` covers them all.
- On a 24 GB GPU, use `--max-chars 24000` when building (conversations are split into
  smaller ones automatically) and `data.max_length=8192`. Anything still too long is
  dropped and reported.
- About 10M training tokens per epoch × 3 epochs takes roughly 3–6 GPU-hours for a 7B
  QLoRA on an A100 (rough estimate).
- The full test set is about 6M prompt tokens of generation, so start with
  `--tasks diag_outcome` or `--limit`.
- `--limit N` scores an evenly spread sample of N test questions, covering most orders
  and tasks.
- On an Apple Silicon Mac, see [mac_poc.md](mac_poc.md): a 1.5B model with the 10 core
  tasks and one conversation per order.
