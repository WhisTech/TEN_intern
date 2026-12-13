# Security check - Task 2

Run the automated checks yourself (I did not execute them):

```
pip install -r requirements-dev.txt
sh scripts/security_check.sh      # bandit (static scan) + pip-audit (known CVEs in deps)
```
CI also runs both on every push.

## Manual review checklist
- [x] No `eval`/`exec`/`subprocess`/`shell=True`; no network calls; no secrets.
- [x] Input CSV: extension check, size limit, row limit, per-text length limit (blocks memory-exhaustion via giant strings), strict label whitelist.
- [x] Text is only ever tokenised and vectorised, never executed, rendered as HTML, or used in file paths.
- [x] Output written only into a freshly created folder; never overwrites; refuses if output path is a file.
- [x] Expected failures show a message without a stack trace.
- [x] Docker image runs as a non-root user.
- [!] `model_*.joblib` uses pickle internally. **Never load a model file from an untrusted source.** This project only writes them.
- [!] Real transaction notes can contain personal data. Do not commit real CSVs or `outputs/` (already in `.gitignore`).
- [!] Pin exact dependency versions before production deployment.
