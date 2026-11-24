# CLAUDE.md

## Repository purpose
TGRIP is a PyTorch Lightning + Hydra codebase for autonomous driving BEV prediction.

## High-level structure
- src/: source code and executable entrypoints
- configs/: Hydra composition tree
  - train_*.yaml and val_*.yaml task configs
  - model/, data/, callbacks/, trainer/, logger/, losses/, hydra/, paths/
- checkpoints/: pretrained and finetuned checkpoint files
- logs/: Hydra/Lightning run outputs
- docker/: container build and runtime scripts

## Configuration system (Hydra)
The project uses Hydra with config composition from configs/.

Important runtime behavior:
- pyrootutils.setup_root(..., indicator=".project-root", pythonpath=True) is used in entry scripts.
- paths.root_dir comes from PROJECT_ROOT env var (configs/paths/default.yaml).
- Hydra outputs are written under logs/<model.name>/<task_name>/runs/... (configs/hydra/default.yaml).

## Deployment and execution environment
The project uses UV for Python management. When running scripts, always use `uv run <script>` to ensure the correct environment is activated.
If new dependencies are needed, you can use `uv add <package>`. ALways check that the environment is healhy.

The project is designed to run in a Docker container for consistency across environments. The Dockerfile and related scripts are in the docker/ directory. When running commands, use `docker exec` to execute them inside the container.
If the container is not running, you can look at the Makefile user-friendly commands and variables for building and running the container.
