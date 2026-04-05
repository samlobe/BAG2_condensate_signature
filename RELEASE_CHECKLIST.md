# Public release checklist

## 1. structural-hierarchical-embed
From `/home/sam/Research/structural-hierarchical-embed`:

```bash
git add .
git commit -m "Prepare public standalone release"
git remote add origin <github-url>
git push -u origin main
git tag v0.1.0
git push origin v0.1.0
```

Then on GitHub:
- create the `v0.1.0` release
- enable Zenodo for the repository
- mint the release DOI

## 2. BAG2_condensate_signature
From `/home/sam/Research/BAG2_condensate_signature`:

```bash
git add .
git commit -m "Prepare IFN BAG2 manuscript release"
git remote add origin <github-url>
git push -u origin main
git tag v0.1.0
git push origin v0.1.0
```

Then on GitHub:
- create the `v0.1.0` release
- enable Zenodo for the repository
- mint the release DOI

## 3. BAG2 Zenodo data bundle
Create one small Zenodo record for manuscript artifacts that are useful but should not live in git.

Recommended contents:
- `model_development/data/processed/`
- `model_development/models/`
- `model_development/results/current_ifn_partition/metrics/`
- `model_development/results/current_ifn_partition/tables/`
- `model_development/results/current_ifn_partition/figures/`
- `model_development/results/current_ifn_partition/pymol/`

Do not include:
- raw motif embedding dumps
- temporary AFDB download directories
- `model_development/data/interim/`
- exploratory private archives

## 4. Final manuscript metadata
Make sure the manuscript cites:
- the GitHub + Zenodo DOI for `structural-hierarchical-embed`
- the GitHub + Zenodo DOI for `BAG2_condensate_signature`
- the Zenodo DOI for the BAG2 manuscript artifact bundle

## 5. Final sanity checks
Run before tagging:

```bash
# BAG2 repo
conda run -n bag2-condensate-signature bash -lc 'cd /home/sam/Research/BAG2_condensate_signature && make fastpath PYTHON=python'

# structural repo
conda run -n esm3 bash -lc 'cd /home/sam/Research/structural-hierarchical-embed && pip install -e .[test] && shembed --help && pytest && shembed analyze-protein --pdb examples/example_Q9BQE5.pdb --fasta examples/example_Q9BQE5.fasta --out /tmp/shembed_release_smoke && rm -rf /tmp/shembed_release_smoke'
```
