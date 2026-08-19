# Portfolio refactor notes

This repository is a security-focused refactor of an academic project that
combined a large Jupyter notebook, Flask and React services, forecasting code,
and an Elasticsearch exercise. The original React/Flask/forecasting source is
preserved under `original_app/`, alongside a smaller reproducible package.

The portfolio version intentionally omits only unsafe or generated artifacts:

- local virtual environments and `node_modules`;
- committed `.env` files and credential text files;
- a Google Cloud service-account private key;
- notebook copies containing embedded GitHub and OpenAI tokens;
- generated model binaries and duplicate application copies.

The published original application now uses environment variables and local
static-image storage. The tested Python package and reproducible public-data
snapshot remain available for a smaller end-to-end benchmark. The untouched
course folder remains local for provenance.
