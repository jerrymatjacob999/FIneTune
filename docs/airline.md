# Airline order model: guide

This guide covers how to fine-tune a model that understands airline orders (offers and
orders, ONE Order / NDC concepts) in detail, starting from your own order-history JSON.

## How it works

1,000 orders is a small dataset if the model only *reads* them. So each order is turned into
**many supervised examples**: the order JSON goes in the prompt, followed by a question, and
the answer is **computed deterministically from the order**. The model learns to read the
structure: references between passengers, segments, items, services and documents; prices
and taxes; payments and balances; and the event history. Labels are always correct, and the
same code scores the model afterwards.

```
your JSON ──adapter──▶ canonical order ──pseudonymize──▶ split by order ──tasks──▶ train/val/test.jsonl
                                                                                   │
                       finetune-train (LoRA/QLoRA) ◀───────────────────────────────┘
                                   │
                       airline-eval  ──▶ accuracy per task and category
```

With the defaults, 1,000 orders gives about 20,000 examples (800 train orders → ~16k
examples, plus 100 validation and 100 test orders that the model never sees in training).

## Step by step

### 1. Put your data in `data/raw/` (git-ignored)

A `.json` file (array, `{"orders": [...]}` wrapper, or one order), a `.jsonl` file, or a
folder of them. Nothing under `data/raw/`, `data/airline/` or `data/synthetic/` is committed.

### 2. Profile the structure

```bash
airline-profile data/raw/orders.json --out docs/my_order_profile.md
```

This lists every field path, its JSON types and how often it appears. **No values** are
included, so the profile is safe to share when writing the adapter.

### 3. Write an adapter

Copy `adapters/example_order_history_adapter.py` to `adapters/my_oms.py` and change the field
names so `adapt(raw)` returns the canonical order (reference below). Status and type
vocabularies are mapped with small dictionaries at the top of the file.

If your export has **one row per history event** rather than one record per order, pass
`--group-by <order id field>`. The adapter then receives
`{"order_id": ..., "events": [rows]}`.

### 4. Build the dataset

```bash
airline-build-data --input data/raw/orders.json --adapter adapters/my_oms.py:adapt --out data/airline
```

Check `data/airline/stats.json`:

- `adapter_errors`: records the adapter failed on. Fix these first.
- `chars_p95`: prompt + answer length. JSON averages about 3 characters per token, so
  `data.max_length` in the training config should exceed `chars_p95 / 3`. Longer examples
  are dropped during training, not truncated.

Useful options:

| option | effect |
|---|---|
| `--view raw` | show the model **your own JSON** instead of the canonical form (answers still come from the canonical order). Use this when the model will be fed your raw orders in production. Corrupted-order validation examples are skipped in this view. |
| `--train-variants 2` | a second pass of questions per training order, with different random targets (passenger, segment, item) and phrasings |
| `--tasks qa_total svc_cancel_segment ...` | build only some tasks |
| `--salt <secret>` | reproducible pseudonyms across builds (keep the salt private) |

### 5. Train

```bash
finetune-train --config configs/airline-1.5b.yaml        # quick baseline, 16-24 GB GPU
finetune-train --config configs/airline-7b-qlora.yaml    # main model, 24 GB+ GPU (4-bit)
```

Before training, get a baseline score for the base model, so you can measure what
fine-tuning adds:

```bash
airline-eval --base Qwen/Qwen2.5-7B-Instruct --data data/airline/test.jsonl --limit 300
airline-eval --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/airline-7b/final --data data/airline/test.jsonl
```

`metrics.json` reports `valid` (parseable answer), `exact` (fully correct) and `f1`
(partial credit on list and object answers) per task and per category.

### 6. Use it

```bash
finetune-generate --base Qwen/Qwen2.5-7B-Instruct --adapter outputs/airline-7b/final \
  --merge-to outputs/airline-7b-merged
```

At inference, send the same system prompt and order layout as in training (see
`SYSTEM_PROMPT`, `serialize_order` and `user_message` in `src/finetune/airline/tasks.py`).
Free-form questions also work, because the model learns the structure as well as the
templates. Accuracy is highest on the trained task types.

## Privacy

Before training, the builder pseudonymizes names, e-mails, phones, birth dates (only the
year is kept), loyalty numbers, booking references and ticket/EMD numbers. It does this
deterministically, so references stay consistent within an order. Free-text fields are
scrubbed of those values, and any other e-mail, phone or card-like number is redacted.
With `--view raw`, the same replacements are applied to your raw JSON. Any personal data
held in fields your adapter does not map is caught only by the e-mail, phone and number
patterns, so check a few records in `train.jsonl` before training.

## Canonical order reference

| field | meaning |
|---|---|
| `order_id`, `owner`, `status`, `created_at`, `channel`, `currency`, `total_amount` | order header. `total_amount` = sum of **active** order item totals |
| `passengers[]` | `pax_id`, `ptc` (ADT/CHD/INF), `given_name`, `surname`, `birth_date`, `email`, `phone`, `loyalty_number` |
| `segments[]` | `segment_id`, `carrier`, `flight_number`, `origin`, `destination`, `departure`, `arrival`, `cabin`, `status` |
| `order_items[]` | `item_id`, `type` (FLIGHT, SEAT, BAG, MEAL, LOUNGE, WIFI, PRIORITY, FEE, ...), `status`, `price {base, taxes[{code, amount}], total}`, `fare_basis` |
| `order_items[].services[]` | `service_id`, `pax_id`, `segment_ids[]`, `status`, `description`: the passenger × segment delivery units |
| `payments[]` | `payment_id`, `type` (PAYMENT/REFUND), `method`, `amount`, `status`, `timestamp`. Only settled statuses (SUCCESS, SETTLED, CAPTURED, ...) count |
| `documents[]` | `doc_id`, `type` (TICKET/EMD), `pax_id`, `item_ids[]`, `status`, `issued_at` |
| `history[]` | `event_id`, `timestamp`, `type`, `actor`, `channel`, `description`, `item_ids[]`, `amount` |

Event types used in the synthetic data (yours may differ, and that is fine): ORDER_CREATED,
PAYMENT, DOCUMENT_ISSUED, ITEM_ADDED, ITEM_CANCELLED, REFUND, SCHEDULE_CHANGE,
ORDER_CHANGED, PAX_UPDATED, ORDER_CANCELLED.

Statuses CANCELLED, REFUNDED, VOID, EXCHANGED and REMOVED count as inactive; anything else
counts as active.

## Tasks

| category | task | what the model learns |
|---|---|---|
| qa | `qa_passengers`, `qa_itinerary` | passengers and PTCs, chronological itinerary |
| qa | `qa_total`, `qa_tax_breakdown`, `qa_payment_status` | totals, taxes by code, paid / refunded / balance due |
| qa | `qa_pax_services`, `qa_item_details`, `qa_documents`, `qa_ancillaries` | item → service → passenger/segment links; tickets and EMDs |
| hist | `hist_timeline`, `hist_event_counts`, `hist_creation`, `hist_last_change`, `hist_item_lifecycle` | reading the order history |
| svc | `svc_cancel_segment`, `svc_remove_item`, `svc_pax_links` | impact analysis for servicing |
| ext | `ext_summary`, `ext_customer_itinerary` | structured summaries, customer-facing text |
| val | `val_issues` | consistency checking: clean orders plus copies with one injected fault |

Validation issue codes: TOTAL_MISMATCH, ITEM_PRICE_MISMATCH, UNPAID_BALANCE, OVERPAID,
DANGLING_PAX_REF, DANGLING_SEGMENT_REF, DANGLING_ITEM_REF, MISSING_TICKET,
ACTIVE_SERVICE_ON_CANCELLED_SEGMENT, HISTORY_OUT_OF_ORDER.

### Adding a use case

Add a function to `src/finetune/airline/tasks.py`:

```python
@task("qa_infant_links", "qa")
def t_infants(o, rng):
    infants = [p for p in o["passengers"] if p.get("ptc") == "INF"]
    if not infants:
        return []          # task does not apply to this order
    return [qa("Which passengers are infants? Return a JSON list of pax_id.",
               [p["pax_id"] for p in infants])]
```

Then rebuild the dataset. The test `test_gold_answers_score_perfectly` checks that every
task's answers can be scored.

## Synthetic data

`airline-synth --n 1000` generates internally consistent orders with realistic histories:
ancillaries added and cancelled with refunds, schedule changes, voluntary changes with
change fees and ticket exchanges, full cancellations with cancellation fees, and pending
payments. Use it to try the pipeline end to end, or to augment real data, for example by
mixing 1,000 real and 1,000 synthetic orders. Real orders should dominate the validation and
test sets.
