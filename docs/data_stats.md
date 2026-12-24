# Enron data statistics (auto-generated)

- Files parsed: 517,401
- Unique emails after dedup: 254,138
- Invalid or missing dates: 475
- Bulk-tagged: 14,082 (5.5%)
- Non-bulk, valid-date emails: 239,586
- Sent by an @enron.com address: 77.7%
- Sent by a mailbox owner: 44.2%
- Distinct senders (person ids): 19,632
- Mailbox owners: 150; with role: 110
- Median recipients per email: 1

## Splits (non-bulk, valid date)

| split | from | to | emails |
|---|---|---|---|
| history | 2000-01-01 | 2001-01-01 | 63,883 |
| train | 2001-01-01 | 2001-07-01 | 64,851 |
| val | 2001-07-01 | 2001-08-01 | 7,093 |
| test | 2001-08-01 | 2001-10-01 | 16,527 |
| test_shift | 2001-10-01 | 2002-01-01 | 56,395 |
| out of window | | | 30,837 |

## Pair history

```
Directed pairs (owner-involved): 60,275
Pairs with >=1 email before train start: 21,133
Pairs with >=5 emails before train start: 4,364
History length before train (p50/p75/p90/p99): {0.5: 0.0, 0.75: 1.0, 0.9: 3.0, 0.99: 31.0}
Both ends are owners: 2,455
```
