# Security check - Task 1

Run the automated checks yourself (I did not execute them):

```
pip install -r requirements-dev.txt
sh scripts/security_check.sh      # bandit (static scan) + pip-audit (known CVEs in deps)
```
CI also runs both on every push.

## Manual review checklist
- [x] No `eval`/`exec`/`subprocess`/`shell=True`; no network calls.
- [x] No secrets in code; settings contain no credentials.
- [x] Input CSV: extension check, size limit (`max_input_mb`), row limit (`max_records`), numeric coercion and range checks.
- [x] Output written only to a freshly created folder; no overwriting; refuses if the output path is a file.
- [x] Error messages do not leak stack traces for expected failures.
- [x] Docker image runs as a non-root user.
- [!] `model.joblib` uses pickle internally. **Never load a model file from a source you do not trust.** This project only writes it and never loads one.
- [!] Pin exact versions (`pip freeze`) before real production deployment.
