# Data card — Enron (MailFusion Track A)

## Source
- Corpus: CMU Enron Email Dataset, version of 7 May 2015 (`enron_mail_20150507.tar.gz`)
- URL: https://www.cs.cmu.edu/~enron/
- Download date: ____
- SHA-256 of tarball: ____ (`sha256sum enron_mail_20150507.tar.gz`)

## Known issues (from the source page and literature)
- About 150 mailboxes, mostly senior management. Only owner-involved pairs are fully visible.
- Some messages were deleted after redaction requests.
- Invalid addresses were rewritten to `user@enron.com` or `no_address@enron.com` (removed here).
- No attachments in this version.
- No SPF/DKIM/received-chain headers. Header-authentication features are not possible.
- April 2026 report questioning the corpus's authenticity (zenodo 19425640 / 19657681): possible forged
  executive mail. Treated here as possible label noise in "legitimate" mail. Status of our check: ____

## Processing (code: src/s1..s6, commit ____)
- Deduplication key: sender + sorted recipients + minute + normalised subject + new-text hash
- Bulk rule: sender patterns in config.py, or > 50 recipients
- Alias table: inferred from sent folders + manual overrides (N = ____)
- Roles source: ____ ; owners with role: ____ / ____

## Statistics
(paste reports/data_stats.md here)

## Splits (frozen on ____)
(paste splits.json here)

## Ethics and privacy
- Public corpus released by FERC. Used for research only; no attempt to re-identify or contact anyone.
- Injected attacks will be clearly marked synthetic and never mixed into released "real" mail without a label.
- Ethics advice reference: ____
