# Submission Checklist

## GitHub Repository

- [ ] Public repository is created.
- [ ] `README.md` contains environment setup, data preparation, train commands, test commands.
- [ ] `environment.yml` is committed.
- [ ] External repo commit hashes are recorded in `docs/references.md`.
- [ ] Large data, outputs, and weights are excluded from Git.

## Task 1 Results

- [ ] Object A COLMAP reconstruction succeeds.
- [ ] Object A 2DGS training finishes.
- [ ] Background 2DGS training finishes.
- [ ] Object B threestudio generation finishes.
- [ ] Object C Magic123 generation finishes.
- [ ] Fusion scene render video is generated.
- [ ] Screenshots for A/B/C/background/fusion are saved.
- [ ] Geometry, texture, time, and VRAM comparison table is completed.

## Task 2 Results

- [ ] CALVIN environment B is converted or loaded.
- [ ] CALVIN environments A+B+C are converted or loaded.
- [ ] ACT-B training finishes.
- [ ] ACT-ABC training finishes.
- [ ] Both models are evaluated on environment D.
- [ ] WandB or SwanLab training curves are exported.
- [ ] Zero-shot success rate or action error table is completed.
- [ ] Visual distribution shift / action chunking analysis is written.

## Report PDF

- [ ] CVPR/NeurIPS-style LaTeX template is used.
- [ ] Homepage includes names, student IDs, and division of labor.
- [ ] Report includes background, dataset, method, experiments, results, and deep analysis.
- [ ] GitHub link is included.
- [ ] Model weight download link is included.

## Model Weights

- [ ] Best Task 2 ACT-B checkpoint is uploaded.
- [ ] Best Task 2 ACT-ABC checkpoint is uploaded.
- [ ] Task 1 final assets or generated meshes are uploaded if too large for Git.
- [ ] Sharing permissions are open to the TA.
- [ ] Extraction code, if any, is clearly written in the report.

