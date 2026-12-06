# Daily run on the newest articles (press, radio, TV)

`ngramsci daily` (src/ngramsci/flux.py) processes each day what the scrapers produced since the last run. It needs
**one cluster** (cca) and nothing from the laptop: no ssh sockets, no `ship-text`.

## How the data flows

```
saclay ("gallica", Elias's crons)                Hugging Face buckets (7 days)            cca (bdecourson)
  scrape CSVs ── envoyer_lots, every 30 min ──>  corto2corto/transfert-presse  ── daily ──>  flux/<corpus>/days/<day>/text
  radio CSVs  ── envoi.sh, every 15 min ─────>  corto2corto/transfert-radio                    │ Slurm chain, fused mode
  TV (to do)  ── same program, own bucket ───>  corto2corto/transfert-tv?                      v
                                                                                     regicid/qcoref-flux (private)
                                                                                       <corpus>/<day>/{quotes,mentions,
                                                                                       entities,characters,portrayal_all,...}
```

A lot is a raw byte range of a scrape CSV (`id,url,titre,auteur,date,section,free,contenu`, no header). The daily
run takes every lot it has not taken yet, keeps the documents it has not seen yet (doc_id `<media>_<id>`; radio:
`rtl_20261118_08`) dated within the last 10 days, drops excluded outlets, and writes the day's shards. It then submits
one chain of Slurm jobs per unfinished day (stages that share a partition share a job):

| job | partition (cca) | stages | env |
|---|---|---|---|
| 1 | gpu_v100 | parse_ner, quotes | propp, quotes |
| 2 | gpu_h100 | qwen | vllm (squashfs) |
| 3 | htc, 8 cores | assemble, quote_links | assemble |
| 4 | gpu_v100 | portrayal, then publish | portrayal, flux |

Each job runs `ngramsci run` (fused mode) on the day dir: no hub board, no claims. A rerun skips what is done.
Jobs are chained with `afterok`. A day that fails is resubmitted by the next daily run, 3 tries at most. Days are
published to `regicid/qcoref-flux` (private), text and tokens excepted. A day's `PUBLISHED` file lists its shards.

Sizes: about 5,000 press articles a day (1 shard) and 120 radio hours (1 shard). The whole chain takes a few hours
of compute; most of the delay is waiting in the GPU queues.

## Order of setup

1. **saclay (Elias).** Nothing new for the press: `cron_envoi_lots.sh` already feeds the bucket.
   - Radio: give `regicid` read access to `corto2corto/transfert-radio`. Right now it returns 404 to our token.
   - TV: when the TV CSVs exist in the same format (one row per hour, like the radio), send them with
     `scripts.envoyer_lots` and its own `LOTS_BUCKET`/`MEDIA_PREFIXE=tv_`, then copy `corpora/flux_radio.yaml` to
     `flux_tv.yaml` with the new bucket.
   - The ready-made cca environment lives in `saclay:/data/ngramsci_env/` (see below).
2. **cca, once.**
   - Install (or update) the environments and models.
   - Add an env `flux` to the cca entry of `sites.local.yaml`: huggingface_hub ≥ 1.3, for buckets.
   - Add the `quotes` env.
   - Make sure the HF token on cca can read the buckets and write to `regicid/qcoref-flux`.
3. **cca, test.** Run `ngramsci daily --corpus corpora/flux_presse.yaml --site cca --dry`. It ingests and prints the
   job scripts without submitting. Then run it without `--dry`, follow the four jobs, and check
   `regicid/qcoref-flux`.
4. **cca, schedule.** Pick one of these (see below).
5. **Every morning.** Look at `$work/logs/ngd-*` or at the hub repo. Nothing else is needed.

Winston and ruche are not needed for the daily run: the daily volume fits on cca. Ruche closes on 23 Dec 2026.
Winston is the fallback if cca's GPU queues block for days. Its two Ada GPUs have no queue, and cron works there.

## Scheduling on cca

cca forbids or discourages cron on its login nodes, so use one of these:

- **Self-resubmitting job (works everywhere).** `--resubmit 05:30` queues the same command as a small htc job for
  tomorrow 05:30. That job does the day's work, then queues the next one. Start it once by hand:
  ```
  cd $code && NGRAMSCI_SITE=cca python -m ngramsci.cli daily --corpus corpora/flux_presse.yaml --resubmit 05:30
  ```
  `squeue -n ngd-scheduler` shows the pending run. `scancel` stops it. Only one scheduler job is ever queued.
- **scrontab** (Slurm's cron, if enabled at the site): `scrontab -e`, then
  `30 5 * * * cd $code && <activate flux env> && python -m ngramsci.cli daily --corpus corpora/flux_presse.yaml --site cca`.

Use one scheduler per corpus (flux_presse, flux_radio, later flux_tv), or one script that runs them one after another.

## What to know

- **The bucket keeps 7 days.** If the scheduler stops for more than a week, articles are lost to the daily run. They
  are still in the saclay CSVs: catch up with `ngramsci extract` + a normal corpus, as for presse7.
- **First run.** `seen_ids.txt` starts empty and `min_days: 10`. The first run therefore also takes articles of the
  last 10 days that presse7 already processed. Either accept the overlap, or seed `seen_ids.txt` with the doc_ids of
  presse7 (`cut -f1` of its shards' doc_ids) before the first run.
- **Outlets missing from the bucket**: L'Humanité (in presse7, from the saclay CSV) is not sent by `envoyer_lots`;
  ask Elias to add it if it should be in the daily run. `ouest_france_fil` and `agence_api` are never sent.
- **Test of 6 Dec 2026 (laptop, dry run)**: 1,282 lots (65 MB) downloaded in 37 s → 35,485 new articles over 7 days
  (~5,500 a day, Ouest-France ~1,400), 27,894 rows dated more than 10 days back dropped (old articles the scrapers
  catch up on), 84 lots of excluded outlets skipped.
- **Re-scraped articles** keep their doc_id and are not processed twice. Corrections to an article are not picked up.
- **Le Monde, Ouest-France group** use non-numeric ids (Algolia): handled, the doc_id is just a string.
- **Excluded outlets** (flux_presse.yaml): agence_api, ouest_france_fil, gala, voici, l_equipe, le_marin,
  voiles_et_voiliers, society. Telerama stays, as in presse7.
- **The private text stays on cca** (`$work/flux/<corpus>/days/<day>/text`). Only derived outputs go to the hub.
- **Hub rate limit.** One commit per corpus per day: far from the limit.
- **Code updates.** Jobs run the cca checkout (`git pull` there). The scheduler job picks up a new checkout the next
  day.
- **Logs.** `$work/logs/ngd-<corpus>-<day>-<j>_<jobid>.out` per job. `$work/logs/ngd-scheduler_*.out` for the
  ingestion.
