# BusTracker-sim

This directory provides the schema, synthetic initialization data, workload
generator, template dictionary, and archived held-out SQL for the BusTracker-sim
index recommendation case study in QuadraFormer+.

| File | Purpose |
| --- | --- |
| `combinedTiramisuSchema.sql` | Database schema and existing indexes |
| `tiramisu-sim/insert.sql` | Archived synthetic initialization data |
| `generate_simulate_workload.py` | Base-data generation and query parameter sampling |
| `tiramisu/template_param_string_dict_modified.csv` | SQL templates and parameter metadata |
| `held-out/tiramisuworkload_baseline_selects.sql` | Archived two-day SQL workload (5,690 SELECT statements) |

## 1. Database initialization

Use PostgreSQL 13.20 on Ubuntu 20.04 with [HypoPG 1.4.1](https://github.com/HypoPG/hypopg/releases/tag/1.4.1)
and [Dexter](https://github.com/ankane/dexter) installed. Follow their installation
instructions for the database extension and command-line tool. Run the commands
from this directory using a PostgreSQL administrator with access to the `postgres`
role. Use a new disposable database; the schema script contains `DROP SCHEMA`
statements. Configure authentication outside this repository.

For this public setup, install HypoPG 1.4.1, following the bundled Dexter instructions. With the PostgreSQL 13 development headers and build tools installed, run:

```bash
curl -L https://github.com/HypoPG/hypopg/archive/1.4.1.tar.gz | tar xz
cd hypopg-1.4.1
make PG_CONFIG=/usr/lib/postgresql/13/bin/pg_config
sudo make PG_CONFIG=/usr/lib/postgresql/13/bin/pg_config install
```

Return to the `BusTracker-sim` directory before initializing the database.

```bash
export PGDATABASE=bustracker_sim_repro
createdb "$PGDATABASE"
psql -X -v ON_ERROR_STOP=1 -f combinedTiramisuSchema.sql -f tiramisu-sim/insert.sql
psql -X -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION IF NOT EXISTS hypopg;' -c 'ANALYZE;'
```

Use the supplied initialization SQL for the archived-workload example. Retain
the indexes defined in the schema.

## 2. Index recommendation and replay

The archived workload can be supplied to Dexter as an actual-workload (Oracle)
example. Dexter reports recommendations without creating indexes by default.

```bash
dexter -d "$PGDATABASE" held-out/tiramisuworkload_baseline_selects.sql
```

For a controlled comparison, run the archived workload before and after creating
the three indexes selected by the Oracle condition in Table 10. The following
commands illustrate the procedure. The example uses the entire archived SQL
file in its original order and measures client-side wall-clock time.

```bash
replay() {
    for run in 1 2 3; do
        /usr/bin/time -f 'elapsed_seconds=%e' \
            psql -X -q -v ON_ERROR_STOP=1 \
            -f held-out/tiramisuworkload_baseline_selects.sql > /dev/null || return 1
    done
}

# Baseline: no additional indexes.
replay || exit 1

# Oracle index configuration reported in Table 10.
psql -X -v ON_ERROR_STOP=1 <<'SQL'
CREATE INDEX repro_i1 ON m.agency (valid_now);
CREATE INDEX repro_i2 ON m.calendar (agency_id);
CREATE INDEX repro_i3 ON dv.notes_message (user_id);
ANALYZE;
SQL

replay || exit 1

# Remove only the indexes created for this example.
psql -X -v ON_ERROR_STOP=1 -c 'DROP INDEX m.repro_i1, m.repro_i2, dv.repro_i3;'
```

For each successful replay, divide 5,690 by the elapsed seconds to obtain QPS
(queries/s). Report the mean and sample standard deviation across the three
runs. Keep the workload and database contents fixed across conditions.

This example reproduces the archive-based Oracle comparison procedure. The
5,690-statement archive is the source workload, not a verified copy of the
timed Table 10 query sequence. The example therefore does not reproduce the exact Table 10 measurements.

## 3. Synthetic data and parameter generation

The generator uses Python, NumPy and pandas. Install the pinned Python
dependencies from the repository root. To generate initialization SQL, run
the following in a separate copy of this directory, because the function
writes `tiramisu-sim/insert.sql`:

```bash
python - <<'PY'
import random
import numpy as np
from generate_simulate_workload import generate_insert_file

random.seed(1024)
np.random.seed(1024)
generate_insert_file(row_count=20000, batch_size=2000)
PY
```

To generate a seven-day example trace using the archived initialization data,
run the sampler with the configuration in the source script's main block:

```bash
python - <<'PY'
import random
import numpy as np
from generate_simulate_workload import generate_simulated_workload_from_templates

random.seed(1024)
np.random.seed(1024)
H = 7 * 24 * 60
SW = 5 * 24 * 60
generate_simulated_workload_from_templates(
        templates_csv_path="tiramisu/template_param_string_dict_modified.csv",
        out_dir="generated-example",
        horizon_minutes=H,
        switch_min=SW,
        seed=2025,
        K_rep_per_template=6,
        mu_scale=0.15,
        window_minutes=60,
        verbose=True,
        fixed_groups={"G1": ["tid_1", "tid_2", "tid_3"],
                      "G2": ["tid_4", "tid_5", "tid_6", "tid_7"]},
        events=[
            (4 * 24 * 60 + 12 * 60, 60, 0.25),
            (1 * 24 * 60 + 8 * 60, 45, 0.5),
            (2 * 24 * 60 + 8 * 60, 45, 0.5),
            (3 * 24 * 60 + 8 * 60, 45, 0.5),
            (4 * 24 * 60 + 8 * 60, 45, 0.5),
            (5 * 24 * 60 + 8 * 60, 45, 0.5),
            (6 * 24 * 60 + 8 * 60, 45, 0.5),
        ],
        group_ratio=0.55,
        gain_hi=1.35,
        gain_lo=0.75,
        switch_tau_minutes=240,
        frac_switched=0.80,

        # 交织/预习/DEX 参数
        interleave_last_hours=48,
        interleave_active_k=6,
        cycle_minutes=12,
        interleave_total_scale=0.35,
        preview_hours=36,
        preview_gain=0.35,
        min_templates_per_minute=4,
        dexter_topk_per_hour=3,
        max_reqs_per_minute=40,
    )
PY
```

The sampler writes the request log and representative advisor workload to
`generated-example/`. Generated examples are separate from the archived
held-out SQL and must not replace it.
