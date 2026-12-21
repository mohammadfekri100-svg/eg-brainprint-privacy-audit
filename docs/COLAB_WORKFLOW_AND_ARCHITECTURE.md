# Project Software Architecture & Quota-Safe Colab Workflow

- Source of truth for code: GitHub (`main` for conference snapshot, `journal-extension` for journal work).
- Shared read-only data/weights: `MyDrive/eeg_privacy_workspace/shared_data/`
- Stage-isolated artifacts: `MyDrive/eeg_privacy_workspace/journal_ext/<EXP_STAGE>/{cache,checkpoints,results,figures}`
