# Halo Search

[Research overview](https://mrdavey.github.io/halo/) · [Qwen report](https://mrdavey.github.io/halo/qwen/) · [Muse report](https://mrdavey.github.io/halo/muse/)

Two independent writeups explore whether fine-tuning with Halo helps astronomers prioritize TESS signals. The six-model [comparison](https://mrdavey.github.io/halo/qwen/comparison.html) is an exploratory appendix. The [observing guide](https://mrdavey.github.io/halo/qwen/tic-288228837-observer.html) follows an existing alert with a separate timing and source investigation.

## Verify or run locally

```sh
git clone --depth 1 --branch halo-showcase-pages https://github.com/mrdavey/halo.git
cd halo
python3 verify/replay.py
python3 -m unittest discover -s verify
python3 -m http.server 8000
```

Visit [localhost:8000](http://localhost:8000/) to browse the local copy. The interactive Muse study displays the three repeated chart runs. The six-model appendix keeps the first exploratory check. The [verification guide](verify/README.md) covers score files, training settings, uncertainty and the observation records. The reports run directly in the browser without accounts or model downloads.

GitHub Pages serves this branch from its root. Keep existing fragment and download links working when updating either report. Verify the published pages and the build commit after publication.

Original site code and figures use [Apache-2.0](LICENSE). The bundled Three.js and typefaces carry their own notices in [assets](assets/). The reports credit TESS, Gaia and Pan-STARRS1. Labels and orbital parameters are adapted from Martinho et al., [ExoMiner++ v1.0.0](https://doi.org/10.5281/zenodo.15466293), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
