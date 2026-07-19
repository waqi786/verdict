# Security

Please do not open public issues containing API keys, credentials, restricted datasets, or submission-system material.

The optional LLM baseline reads credentials from environment variables only:

```bash
OPENAI_API_KEY
ANTHROPIC_API_KEY
```

Do not write these values to source files, notebooks, logs, result CSVs, or documentation.
