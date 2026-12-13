# PV Inverter Voltage Control on a 33-Bus Feeder

[![PV feeder tests](https://github.com/MuhammedBurakSipahi/pv-inverter-voltage-control/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MuhammedBurakSipahi/pv-inverter-voltage-control/actions/workflows/tests.yml)

This project compares four ways to choose reactive power setpoints for three PV inverters on the Baran–Wu 33-bus feeder. The reference method solves a continuous, nonconvex, lossy DistFlow model with Gurobi. It minimizes the sum of squared reactive power setpoints normalized by inverter ratings, subject to feeder equations, voltage limits and inverter capability.

![Baran–Wu 33-bus feeder with inverters at buses 6, 18 and 33](assets/baran-wu-33-bus.png)

The MLP takes 67 inputs and predicts three reactive power setpoints. Its inputs are active and reactive loads at 32 non-reference buses and the three inverters’ active PV outputs. The Gurobi setpoints are training targets. The baseline MLP supplies a solver start after an AC check and correction when needed. The augmented MLP is used by both raw AI and AC-checked AI.

## Recorded results

The four methods were evaluated on 864 five-minute intervals from February 7, 16 and 25, 2025. Queensland demand and solar generation profiles were scaled to the test feeder. Each method ran once in a separate, single-threaded process, in fixed order. A common pandapower AC power flow assessed the final setpoints.

| Method | Feasible intervals | Voltage violations | Capacity violations | Mean time (ms) | Total time (s) | Mean total abs. Q (MVAr) | Active line loss (MWh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw AI | 690/864 | 174 | 0 | 0.133 | 0.115 | 0.4690 | 5.9424 |
| AC-checked AI | 864/864 | 0 | 0 | 16.358 | 14.133 | 0.4740 | 5.9407 |
| Direct Gurobi | 864/864 | 0 | 0 | 156.255 | 135.004 | 0.4445 | 5.9496 |
| AI-started Gurobi | 864/864 | 0 | 0 | 115.303 | 99.621 | 0.4445 | 5.9495 |

Feasibility uses a voltage band of 0.95–1.05 p.u. with a numerical tolerance of 1e-6 p.u. Decision times include method-specific AC checks, corrections and start preparation. The common final AC assessment is outside the decision timer. In this run, direct Gurobi took 9.55 times as long as AC-checked AI, and the AI starting point reduced total solver decision time by 26.2%. The correction can return an infeasible command when it cannot resolve a violation. The timing and feasibility results apply to these test conditions. See the [recorded summary](results/reference/summary.json) for per-day metrics and input and model hashes.

## Paper

[Read the IEEE PES-format paper (PDF)](docs/PV_Inverter_Voltage_Control_IEEE_PES.pdf).

## Run the feeder tests without Gurobi

Use Python 3.12 and run these commands from the repository root.

```bash
python3.12 -m venv .venv-tests
source .venv-tests/bin/activate
python -m pip install -r requirements-test.txt
PYTHONPATH=03_model_ve_kod python -m unittest discover -s tests -v
```

The tests cover network construction, inverter reactive power limits, AC power balance and the voltage response to reactive power. They exercise the pandapower layer. Solver optimality, trained models and the recorded benchmark are outside this suite.

## Run the project

The recorded environment used Python 3.12 on macOS with the [pinned versions](03_model_ve_kod/requirements-lock.txt). The optimization and correction steps require a working Gurobi license. Run the commands below from the repository root in a macOS or Linux shell.

### 1. Set up the environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r 03_model_ve_kod/requirements-lock.txt
```

### 2. Solve one 33-bus scenario

```bash
python 03_model_ve_kod/deney_33_bara.py
```

This prints the three inverter commands, voltage results and the difference between the Gurobi and AC power-flow voltages. It also writes the complete result to `05_deneyler/D005_33_bara_kayipli/sonuc.json`.

### 3. Run the three-day comparison and generate plots

Download the three February 2025 archives from [AEMO NEMWeb](https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/2025/MMSDM_2025_02/MMSDM_Historical_Data_SQLLoader/DATA/). The commands save them under the filenames the loader expects.

```bash
mkdir -p aemo-archives
base='https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/2025/MMSDM_2025_02/MMSDM_Historical_Data_SQLLoader/DATA'
for table in DISPATCHREGIONSUM DISPATCH_UNIT_SCADA TRADINGPRICE; do
  curl --fail --location --output "aemo-archives/${table}.zip" \
    "${base}/PUBLIC_ARCHIVE%23${table}%23FILE01%23202502010000.zip" || break
done

python 03_model_ve_kod/ai/aemo_uc_gun_karsilastirma.py --arsiv aemo-archives
MPLBACKEND=Agg python 03_model_ve_kod/ai/aemo_uc_gun_grafikleri.py
```

If the three processed day files already exist under `04_veri/ham/D029_aemo/`, run the comparison without `--arsiv`.

The benchmark uses the pretrained checkpoints in [`models/`](models). It writes decision CSVs and a new `sonuc.json` to `05_deneyler/D029_aemo_uc_gun/`. Plots go to `06_sonuclar/grafikler/D029_aemo_uc_gun/`. Raw AEMO downloads, processed input profiles and generated experiment outputs are kept local.

### 4. Retrain the models (optional)

```bash
python 03_model_ve_kod/ai/egit.py
python 03_model_ve_kod/ai/d019_egitim_kapsami.py
```

The first script recreates the baseline training, validation and test split from the bundled synthetic scenarios. The second recreates the augmented model using the saved voltage-margin labels and additional Gurobi-labeled scenarios. The augmented model’s original validation set shares some load–PV groups with the additional training set. Its separate 300-scenario test set is fixed before fitting. The three Queensland days are separate from training. Retraining writes checkpoints to `05_deneyler/`; the benchmark defaults to the frozen files in `models/`.

## Data sources

- **Feeder:** Baran and Wu’s [33-bus test case](https://doi.org/10.1109/61.25627), loaded through pandapower’s `case33bw`. The three PV inverters are study additions.
- **Time series:** Australian Energy Market Operator (AEMO). `DISPATCHREGIONSUM.INITIALSUPPLY` provides scheduled demand, and `DISPATCH_UNIT_SCADA.SCADAVALUE` provides generation from Clermont, Daydream and Lilyvale. Each day’s peak demand is scaled to the feeder’s 3.715 MW nominal load. Each PV series is scaled to its 1 MW model unit. The runner also reads `TRADINGPRICE.RRP` for its auxiliary cost outputs. The [archive manifest](data_sources/aemo-february-2025.json) records filenames and SHA-256 hashes from the original run.
- **Training data:** Synthetic feeder scenarios with three Gurobi-derived reactive power labels per scenario.
