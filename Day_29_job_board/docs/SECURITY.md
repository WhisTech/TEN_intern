# Security review

- The default dataset is synthetic and contains no personal applicant information.
- CSV inputs are treated as untrusted and validated before numerical processing.
- YAML is loaded with `yaml.safe_load`; arbitrary object constructors are not enabled.
- No network calls, scraping, authentication, or secrets are needed.
- `.env`, generated data, reports, and caches are excluded from version control.
- Do not commit real applicant records, API keys, passwords, or personally identifiable information.
- Jupyter notebooks can execute arbitrary code: open only trusted notebooks and review cells before running.
- CSV files intended for spreadsheet use may require formula-injection mitigation before being shared with end users; this training dataset is not an export-ready applicant report.

## Remaining production work

Before a real public job-board deployment, add authentication and authorization, database constraints, audit logging, rate limiting, upload size limits, malware scanning, privacy retention controls, and security review of all external integrations.
