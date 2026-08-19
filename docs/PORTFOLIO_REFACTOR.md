# Portfolio refactor notes

This repository is a security-focused refactor of an academic project that
originally combined a large Jupyter notebook, Flask and React services, model
code, and an Elasticsearch exercise.

The portfolio version intentionally omits:

- local virtual environments and `node_modules`;
- committed `.env` files and credential text files;
- a Google Cloud service-account private key;
- notebooks containing embedded GitHub and OpenAI tokens;
- generated model binaries and duplicate application copies.

The replacement code uses environment variables, a tested Python package,
small optional integrations, and a reproducible public-data snapshot. The
original course folder remains local and unchanged for provenance.
