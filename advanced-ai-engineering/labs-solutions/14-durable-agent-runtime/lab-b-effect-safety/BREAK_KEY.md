# LAB B — Instructor Key

Open only after submitting the lab report. No planted-bug file in this lab.

## Observed reference results (`run_effects.py`)

| case | atomic: result, balance | check-then-act: result, balance |
|---|---|---|
| W1, W2 | dispatched r-1, 70 | dispatched r-1, 70 |
| W3 | reconciled r-1, 70 | reconciled r-1, 70 |
| W4 | from_history r-1, 70 | from_history r-1, 70 |
| C1 | APPLIED + REPLAYED, 70 | APPLIED + APPLIED, 40 |
| C2 | KEY_CONFLICT, 70 | KEY_CONFLICT, 70 |
| C3 | STALE_EPOCH, 100 (stale debit of 30 refused) | same |
| R1 with ledger | reconciled r-1, 70 | reconciled r-1, 70 |
| R1 blind retry | APPLIED, 40 | APPLIED, 40 |

C3 balance is 100 because the newer owner's write in this fixture debits 0.

Interleavings: atomic 0/6 (two deliveries) and 0/90 (three) with a duplicate;
check-then-act 11,172 of 11,390 orders (two deliveries). This fraction counts orders,
not likelihood: real timing does not pick orders uniformly.

Crash sweep, one delivery then one retry: atomic 0 wrong of 7 boundaries;
check-then-act 2 of 8 (`after:add:account`, `before:put:idem`: debit done, key not
yet recorded).

W2 in the check-then-act row crashes before the debit. Its dangerous windows are the
two above, not W2.

## Verdict on the hypothesis

Supported in this simulation: atomic storage gave no duplicate under any interleaving
or crash point, check-then-act did. This largely follows from the model, because
`TxStore.transaction` is atomic and serialised by definition. It checks the learner's
code against the contract; it says nothing about a product.

## Common wrong answers

- A debit written as read-then-overwrite: concurrent duplicates become a lost update,
  the balance reads 70 and the double application is invisible in the balance. Count
  APPLIED responses and receipts too.
- A ledger consulted inside `deliver`: safer, but then the lab's R1 blind retry does
  not happen; the test expects the key table to be the only delivery guard.
- Stale read: a recovery that asks a lagging replica sees "absent" after a commit and
  dispatches. With an atomic receiver the dispatch is still harmless inside retention;
  after expiry it is not. Read from the authoritative copy.
- Saga: after a crash, querying before re-executing is good practice; with a keyed
  service re-executing is also safe, so tests do not force it.
