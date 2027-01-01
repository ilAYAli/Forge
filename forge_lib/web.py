from __future__ import annotations

import copy
import hashlib
import datetime
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .cloud import BILL_SECONDS, cloud_pools, cost_records, read_bill, recent_cost, refresh_bill, run_cloud_until, run_cost_texts, run_cost_usd, run_usd_per_hour, settle_costs, usual_usd_per_hour
from .core import *
from .engine_names import with_versions
from .reports import (
    SPRT_DEFAULT_ENGINE_FILTER,
    SPRT_DEFAULT_REFERENCE_ENGINE,
    SPRT_DEFAULT_REFERENCE_NET,
    SPRT_DEFAULT_TC_FILTER,
    sprt_score_report,
)
from .status import (
    PROGRESS_GRAPH_VERSION,
    configured_coordinator_runs,
    coordinator_host_is_local,
    format_status_values,
    parse_timestamp_epoch,
)
from .sprt_hosts import apply_correction
from .tasks import parse_coordinator, shell_join

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
_FAVICON_PATH = _ASSETS_DIR / "forge.png"


_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Forge Status</title>
  <link rel="icon" type="image/png" href="/favicon.png">
  <style>
    :root {
      --bg: #0e0e10; --bg2: #16161a; --bg3: #1e1e24;
      --text: #c8c8d2; --dim: #767680; --border: #232329;
      --yel: #d4a822; --grn: #4db36a; --red: #d95f5f; --blu: #5a9ecf;
      --font: 'SF Mono','JetBrains Mono','Fira Code',ui-monospace,monospace;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: var(--bg); color: var(--text); font-family: var(--font);
           font-size: 14px; line-height: 1.4; }
    header { display: flex; align-items: center; gap: 10px; padding: 7px 14px;
             border-bottom: 1px solid var(--border); position: sticky; top: 0;
             background: var(--bg); z-index: 10; font-size: 13px; }
    #dot { width: 8px; height: 8px; border-radius: 50%; background: var(--grn); flex-shrink: 0; }
    #dot.err { background: var(--red); }
    #coord { color: var(--dim); }
    #ts { color: var(--dim); margin-left: auto; }
    .top-btn { background: none; border: 1px solid var(--border); border-radius: 4px;
             color: var(--dim); font-family: var(--font); font-size: 11px;
             padding: 1px 7px; cursor: pointer; text-decoration: none; }
    #sound.on { color: var(--yel); border-color: rgba(212,168,34,.45); }
    .top-btn:hover { color: var(--text); border-color: var(--dim); }
    .top-tabs { display: flex; gap: 3px; }
    .top-tab { color: var(--dim); text-decoration: none; padding: 2px 7px;
               border-radius: 4px; font-size: 11px; }
    .top-tab:hover { color: var(--text); background: var(--bg3); }
    .top-tab.active { color: var(--yel); background: rgba(212,168,34,.1); }
    #err { display: none; padding: 6px 14px; background: rgba(217,95,95,.1);
           color: var(--red); border-bottom: 1px solid rgba(217,95,95,.2); font-size: 13px; }
    #runs { padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; }
    .history-nav { display:flex; align-items:center; justify-content:center; gap:10px;
                   padding:7px; color:var(--dim); font-size:11px; }
    .history-nav.top { position:sticky; top:39px; z-index:8; background:rgba(14,14,16,.96);
                       border-bottom:1px solid var(--border); }
    .history-label { margin-right:auto; color:var(--text); font-weight:600; }
    .history-nav button { background:none; border:1px solid var(--border); border-radius:4px;
                          color:var(--dim); font:11px var(--font); padding:2px 8px; cursor:pointer; }
    .history-nav button:hover:not(:disabled) { color:var(--text); border-color:var(--dim); }
    .history-nav button:disabled { opacity:.35; cursor:default; }

    /* run card */
    .run { border: 1px solid var(--border); border-radius: 7px; overflow: hidden; }
    .aws-menu .actions-list { min-width: 170px; }
    .aws-menu .act { display: flex; justify-content: space-between; gap: 14px; }
    .aws-menu .act.chosen { color: var(--text); border-color: var(--dim); }
    .run-actions { display: flex; gap: 6px; }
    .run:has(.actions-menu[open]) { overflow: visible; position: relative; z-index: 30; }
    .run.current { border-color: rgba(77,179,106,.4); border-width: 2px; }
    .run.stopping { border-color: rgba(200,142,74,.65); }
    .run.failed  { border-color: #3d2424; }
    .run.stopped-early { border-color: rgba(200,142,74,.65); }
    .run.done    { border-color: var(--border); opacity: .65; }
    .run.queued  { border-color: rgba(212,168,34,.6); border-width: 2px; }
    .run.expanded {
      border-color: #314252;
      box-shadow: inset 3px 0 0 rgba(90,158,207,.72), inset 0 0 0 1px rgba(90,158,207,.16);
    }
    .run.stopped-early.expanded {
      border-color: rgba(200,142,74,.78);
      box-shadow: inset 3px 0 0 rgba(200,142,74,.72), inset 0 0 0 1px rgba(200,142,74,.16);
    }

    /* run header — always visible */
    .run-hdr { user-select: text; background: #1b1b21; padding: 8px 12px;
               cursor: pointer; border-bottom: 1px solid #2b2b32; }
    .run-hdr:hover { background: #22222a; }
    .run.expanded .run-hdr { background: #20282b; border-bottom-color: #39474d; }
    .run.expanded .run-hdr:hover { background: #253035; }
    /* the border tells the state, also when the run is open: green active, yellow queued */
    .run.current.expanded { border-color: rgba(77,179,106,.5); }
    .run.queued.expanded { border-color: rgba(212,168,34,.7); }
    .run.stopped-early .run-hdr { background: rgba(200,142,74,.12); }
    .run.stopped-early .run-hdr:hover { background: rgba(200,142,74,.17); }
    .run.stopped-early.expanded .run-hdr { background: rgba(200,142,74,.2); border-bottom-color: rgba(200,142,74,.34); }
    .run.stopped-early.expanded .run-hdr:hover { background: rgba(200,142,74,.25); }
    .run-hdr-top { display: flex; align-items: center; gap: 8px; }
    .arrow { color: var(--dim); cursor: pointer; font-size: 10px; flex-shrink: 0; transition: transform .15s; user-select: none; }
    .arrow.open { transform: rotate(90deg); }
    .run-name { min-width: 0; overflow: hidden; text-overflow: ellipsis;
                white-space: nowrap; font-weight: 600; cursor: text; }
    /* The row is a flex box: a space in the text would be dropped. */
    .run-time-separator { margin: 0 6px; }
    .run-start, .run-elapsed, .run-completion, .run-time-separator { color: var(--dim); font-size: 12px; font-variant-numeric: tabular-nums; flex-shrink: 0; }
    .run-timing { display:inline-flex; align-items:center; gap:0; flex-shrink:0; }
    .run-start { width: 12ch; margin-left: 8px; }
    .run-completion { color: var(--yel); }
    .run-spacer { flex: 1; min-width: 0; }
    .verdict-warn { color: var(--yel); font-weight: 600; }
    .badge { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 10px; flex-shrink: 0; }
    .badge.current { background: rgba(77,179,106,.16); color: var(--grn); }
    .badge.stopping { background: rgba(200,142,74,.16); color: var(--warn); }
    .badge.failed  { background: rgba(217,95,95,.15);  color: var(--red); }
    .badge.done    { background: rgba(77,179,106,.12);  color: var(--grn); }
    .badge.queued  { background: rgba(212,168,34,.14); color: var(--yel); }
    .badge.stopped { background: rgba(200,142,74,.16); color: var(--warn); }
    .badge.empty   { background: rgba(118,118,128,.12); color: var(--dim); }
    /* summary line below the run name — always visible */
    .run-summary,
    .run-meta { display: flex; align-items: center; gap: 12px; margin-top: 4px;
                padding-left: 18px; font-size: 13px; flex-wrap: wrap; cursor: text; }
    .run-desc  { color: var(--dim); }
    .run-comment { color: var(--warn); }
    .run-state { font-weight: 700; }
    .run-state.stopped-early { color: var(--warn); }
    .run-state.corrected { color: var(--warn); cursor: help; text-decoration: underline dotted; }
    .run-fields { color: var(--text); }
    .games-current { color: var(--yel); font-weight: 600; }
    .elo-pos { color: var(--grn); font-weight: 600; }
    .elo-neu { color: var(--yel); font-weight: 600; }
    .elo-neg { color: var(--red); font-weight: 600; }
    .mobile-score { display: none; }

    /* progress bar */
    .pbar-wrap { height: 2px; background: var(--bg3); }
    .pbar-fill { height: 100%; transition: width .6s ease; }
    .current .pbar-fill { background: var(--yel); }
    .failed  .pbar-fill { background: var(--red); }
    .done    .pbar-fill { background: #8c8c98; }

    /* body — collapsible */
    .run-body { display: none; background: #101014; }
    .run.expanded .run-body { background: #101518; }
    .run-body.open { display: block; }
    .run-tree { margin-left: 24px; padding: 7px 12px 9px 16px;
                border-left: 1px solid #2b2b32; }
    .run.expanded .run-tree { border-left-color: #39515c; }

    /* sections */
    .section { position: relative; padding: 5px 0 6px; }
    .section::before { content: ''; position: absolute; left: -16px; top: 16px;
                       width: 11px; border-top: 1px solid var(--border); }
    .section + .section { border-top: 1px solid rgba(35,35,41,.55); }
    .section-hdr { display: flex; align-items: center; gap: 6px; cursor: pointer;
                   user-select: none; padding: 2px 0; }
    .section-hdr:hover .section-title { color: var(--text); }
    .section-title { font-size: 13px; }
    .section-title.yel { color: var(--yel); }
    .section-title.red { color: var(--red); }
    .section-title.dim { color: var(--dim); }
    .section-detail { display: none; margin-left: 18px; padding: 5px 0 2px 10px;
                      border-left: 1px solid rgba(35,35,41,.7); }
    .section-detail.open { display: block; }

    /* worker summary chips */
    .ws-chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 6px; }
    .chip { font-size: 12px; color: var(--dim); background: var(--bg3);
            padding: 2px 7px; border-radius: 4px; }
    .chip.hi { color: var(--yel); }

    /* task table */
    .task-table { border-collapse: collapse; font-size: 13px; white-space: nowrap; }
    .task-th { color: var(--dim); font-size: 11px; font-weight: normal;
               padding: 2px 14px 4px 0; position: relative;
               border-bottom: 1px solid var(--border); user-select: none; }
    .task-td { padding: 2px 14px 2px 0; cursor:text; }
    .task-row:hover { background: var(--bg3); }
    .host-row .task-td { cursor: pointer; }
    .host-row .arrow { display: inline-block; margin-right: 5px; }
    .host-count { color: var(--dim); }
    .host-group .task-row:not(.host-row) { display: none; }
    .host-group.open .task-row:not(.host-row) { display: table-row; }
    .host-group .task-row:not(.host-row) .td-worker { padding-left: 18px; }
    .td-worker { color: var(--blu); }
    .td-label  { color: var(--dim); }
    .td-id     { color: var(--dim); }
    .td-progress { color: var(--text); }
    .td-output { color: var(--text); }
    .td-rate   { color: var(--dim); }
    .td-eta    { color: var(--yel); }
    .col-resize { position: absolute; right: 0; top: 0; bottom: 0; width: 8px;
                  cursor: col-resize; }
    .col-resize:hover::after, .col-resize.active::after {
      content: ''; position: absolute; left: 3px; top: 0; bottom: 0;
      width: 2px; background: var(--dim); border-radius: 1px; }
    .task-th { cursor: pointer; }
    .task-th.sorted-asc .sort-ind::after  { content: ' ▲'; font-size: 9px; color: var(--yel); }
    .task-th.sorted-desc .sort-ind::after { content: ' ▼'; font-size: 9px; color: var(--yel); }
    .task-graphs { margin-top: 8px; }
    .task-graph { border: 1px solid #2b3442; border-radius: 6px; padding: 10px 12px 8px;
                  background: #171d26; display: grid; gap: 8px; }
    .graph-title { color: #9aa6b8; font-size: 11px; margin-bottom: 2px;
                   display: flex; align-items: center; justify-content: space-between;
                   gap: 12px; white-space: nowrap; overflow: hidden; }
    .graph-title-main { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
    .graph-row { display: grid; grid-template-columns: 58px minmax(240px, 1fr); gap: 10px;
                 align-items: stretch; color: var(--dim); font-size: 11px; }
    .graph-axis { display: flex; flex-direction: column; justify-content: space-between;
                  align-items: flex-end; height: 280px; padding: 7px 0;
                  color: #8d98aa; font-variant-numeric: tabular-nums; }
    .graph-axis .zero { color: #c3ccda; opacity: .78; }
    .graph-plot { position: relative; height: 302px; min-width: 240px; }
    .graph-plot svg { width: 100%; height: 280px; display: block; overflow: hidden; }
    .graph-x-axis { height: 22px; display: flex; align-items: flex-end; justify-content: space-between;
                    padding: 2px 7px 0; color: #8d98aa; font-variant-numeric: tabular-nums; }
    .graph-band { fill: var(--blu); opacity: .18; stroke: none; }
    .graph-line { fill: none; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round;
                  vector-effect: non-scaling-stroke; }
    .graph-grid { stroke: #334052; stroke-width: .75; opacity: .72;
                  vector-effect: non-scaling-stroke; }
    .graph-zero { stroke: #7389a7; stroke-width: .9; stroke-dasharray: 4 6;
                  stroke-linecap: round; opacity: .58; vector-effect: non-scaling-stroke; }
    .graph-bound { stroke: var(--red); stroke-width: .5; stroke-dasharray: 4 7;
                   opacity: .24; vector-effect: non-scaling-stroke; }
    .graph-hit { fill: transparent; pointer-events: all; }
    .graph-crosshair { opacity: 0; pointer-events: none; transition: opacity .08s linear; }
    .graph-live-hover:hover .graph-crosshair { opacity: 1; }
    .graph-crosshair-line { stroke: var(--text); stroke-width: .55;
                            opacity: .62; vector-effect: non-scaling-stroke; }
    .graph-crosshair-readout {
      position: absolute; left: 0; top: 2px; transform: translateX(-50%);
      opacity: 0; pointer-events: none; z-index: 1;
      padding: 1px 4px; border: 1px solid var(--border); border-radius: 3px;
      background: var(--bg2); color: var(--text); font-size: 10px;
      line-height: 1.25; white-space: nowrap; font-variant-numeric: tabular-nums;
    }
    .graph-plot:hover .graph-crosshair-readout { opacity: .95; }
    .graph-value { position: absolute; right: 8px; top: 3px; z-index: 1;
                   color: #a9b4c4; background: rgba(23,29,38,.88); border-radius: 3px;
                   max-width: calc(100% - 16px); overflow: hidden; text-overflow: ellipsis;
                   white-space: nowrap; font-variant-numeric: tabular-nums; padding: 1px 4px; }
    .graph-value.hover { color: var(--text); }
    .graph-row.combined .graph-axis { height: 72px; }
    .graph-row.combined .graph-plot { height: 94px; }
    .graph-row.combined .graph-plot svg { height: 72px; }
    .graph-row.combined .graph-value { display: none; }
    .graph-legend { display: flex; flex-wrap: wrap; gap: 3px 12px; margin: -2px 0 0 68px;
                    color: #9aa6b8; font-size: 11px; }
    .graph-legend-item { display: inline-flex; align-items: baseline; gap: 5px; white-space: nowrap; }
    .graph-legend-dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
    .graph-legend-name { color: var(--text); }
    .graph-legend-value { color: #c3ccda; font-variant-numeric: tabular-nums; }

    @media (max-width: 640px) {
      body { font-size:12px; }
      header { gap:5px; padding:5px 7px; }
      #coord, #aws-cost, #restart, #sound { display:none; }
      #ts { font-size:10px; }
      .top-tab { padding:2px 5px; }
      #runs { padding: 6px 5px; gap:4px; }
      .history-nav { padding:5px 3px; }
      .history-nav.top { top:35px; }
      .run-hdr { padding: 6px 7px; }
      .run-hdr-top { display:grid; grid-template-columns:10px minmax(0,1fr) auto;
                     gap:2px 6px; align-items:center; }
      .run-name { grid-column:2; grid-row:1; }
      .run-hdr-top > .arrow { grid-column:1; grid-row:1; }
      .run-timing { grid-column:2; grid-row:2; color:var(--dim); font-size:10px; }
      .run-actions { grid-column:3; grid-row:2; }
      .run-spacer { display:none; }
      .badge { grid-column:3; grid-row:1; font-size:9px; padding:1px 6px; }
      .run-start { width:auto; margin-left:0; }
      .run-time-separator { margin:0 2px; }
      .run-meta { margin-top:3px; padding-left:16px; gap:5px; font-size:11px; }
      .history-run .run-meta { display:none; }
      .mobile-score { display: grid; grid-template-columns: repeat(5, max-content);
                      justify-content:space-between; column-gap:5px; row-gap:1px;
                      margin:4px 0 1px 16px; color:var(--text); font-size:10px; line-height:1.2;
                      font-variant-numeric: tabular-nums; }
      .mobile-score-label { color: var(--dim); font-size: 9px; font-weight: 700;
                            letter-spacing: .04em; text-transform: uppercase; }
      .mobile-score-value { font-weight: 600; white-space: nowrap; }
      .mobile-score + .run-summary { display: none; }
      .run-summary .field-elo, .run-summary .field-ci, .run-summary .field-llr,
      .run-summary .field-games, .run-summary .field-workers,
      .run-summary .field-speedup { display: none; }
      .run-tree { margin-left: 12px; padding-right: 6px; }
      .section-detail { margin-left: 6px; padding-left: 6px; }
      .task-graph { padding: 9px 7px 7px; }
      .graph-row { grid-template-columns: 44px minmax(0, 1fr); gap: 7px; }
      .graph-value { display: none; }
      .graph-plot { min-width: 0; }
      .graph-legend { margin-left: 51px; gap: 3px 8px; }
      .history-run .run-hdr { padding-top:5px; padding-bottom:5px; }
      .history-run .mobile-score { margin-top:3px; }
      .history-run .pbar-wrap { display:none; }
    }

    @media (orientation: landscape) and (max-height: 560px) {
      header { padding-top:3px; padding-bottom:3px; }
      #coord, #aws-cost, #restart, #sound { display:none; }
      #runs { padding:4px 7px; gap:3px; }
      .history-nav.top { top:31px; }
      .run-hdr { padding:4px 8px; }
      .run-hdr-top { min-height:19px; }
      .run-meta { margin-top:1px; }
      .history-run .run-meta, .history-run .pbar-wrap { display:none; }
      .mobile-score { margin-top:2px; }
      .graph-axis { height:150px; }
      .graph-plot, .graph-plot svg { height:170px; }
      .graph-row.combined .graph-axis { height:54px; }
      .graph-row.combined .graph-plot, .graph-row.combined .graph-plot svg { height:70px; }
    }

    /* pending / fail groups */
    .group-row { font-size: 13px; color: var(--dim); padding: 2px 0; }
    .cmd-list { display: grid; gap: 8px; }
    .cmd-meta { color: var(--dim); font-size: 12px; margin-bottom: 3px; }
    .cmd-line { margin: 0; padding: 7px 8px; border: 1px solid var(--border);
                border-radius: 4px; background: var(--bg); color: var(--text);
                white-space: pre-wrap; overflow-wrap: normal; word-break: normal; overflow-x: auto;
                line-height: 1.4; user-select: text; }

    .empty { color: var(--dim); padding: 10px 0; font-size: 13px; }

    /* worker limits: one row per group of workers with the same limit */
    .limits-menu { position: relative; }
    .limits-btn { color: var(--yel); border-color: rgba(212,168,34,.45); }
    .limits-btn:hover { color: var(--yel); border-color: var(--yel); }
    /* the dropdown: shown on hover, or kept open by a click (touch screens) */
    .limits-pop { display: none; position: absolute; top: 100%; left: 0; z-index: 40; padding-top: 6px;
                  width: max-content; max-width: min(760px, 94vw); }
    .limits-menu:hover .limits-pop, .limits-menu.open .limits-pop { display: block; }
    /* a plain table: worker, limit, why, until */
    .limits { display: grid; grid-template-columns: max-content max-content minmax(0, 1fr) max-content;
              column-gap: 18px; border: 1px solid rgba(212,168,34,.45); border-radius: 7px; background: #17150f;
              padding: 4px 14px; font-size: 13px; box-shadow: 0 6px 18px rgba(0,0,0,.5); }
    .costs { display: grid; grid-template-columns: max-content minmax(0, 1fr) max-content; column-gap: 18px;
             border: 1px solid rgba(212,168,34,.45); border-radius: 7px; background: #17150f;
             padding: 4px 14px; font-size: 13px; box-shadow: 0 6px 18px rgba(0,0,0,.5); }
    .cost-row { display: contents; }
    .cost-row > span { padding: 5px 0; white-space: nowrap; }
    .cost-row + .cost-row > span { border-top: 1px solid #2a2618; }
    .cost-when, .cost-note { color: var(--dim); }
    .cost-run { overflow: hidden; text-overflow: ellipsis; }
    .cost-usd { color: var(--yel); text-align: right; }
    .cost-note { grid-column: 1 / -1; padding: 5px 0; border-top: 1px solid #2a2618; }
    .limit-row { display: contents; }
    .limit-row > span { padding: 5px 0; white-space: nowrap; }
    .limit-row + .limit-row > span { border-top: 1px solid #2a2618; }
    .limit-host { color: var(--text); font-weight: 600; }
    .limit-amount { color: var(--yel); }
    .limit-amount.paused { color: #c88e4a; }
    .limit-reason { color: var(--text); overflow: hidden; text-overflow: ellipsis; }
    .limit-note { color: var(--dim); }
    .limit-until { color: var(--dim); text-align: right; }

    /* run actions menu */
    .run-actions { position: relative; flex-shrink: 0; }
    .actions-menu { position: relative; }
    .actions-menu summary { list-style: none; background: none; border: 1px solid var(--border);
                            border-radius: 4px; color: var(--dim); font-family: var(--font);
                            font-size: 11px; padding: 1px 7px; cursor: pointer; user-select: none; }
    .actions-menu summary::-webkit-details-marker { display: none; }
    .actions-menu summary::after { content: ' ▾'; }
    .actions-menu[open] summary, .actions-menu summary:hover { color: var(--text); border-color: var(--dim); }
    .actions-list { position: absolute; z-index: 20; top: calc(100% + 4px); right: 0;
                    min-width: 110px; padding: 4px; display: grid; gap: 3px;
                    border: 1px solid var(--border); border-radius: 5px;
                    background: var(--bg2); box-shadow: 0 8px 24px rgba(0,0,0,.35); }
    .act { background: none; border: 1px solid var(--border); border-radius: 4px;
           color: var(--dim); font-family: var(--font); font-size: 11px;
           padding: 4px 8px; cursor: pointer; text-align: left; width: 100%;
           text-decoration: none; display: block; }
    .act:hover { color: var(--text); border-color: var(--dim); }
    .act.stop   { border-color: rgba(217,95,95,.4);  color: var(--red); }
    .act.stop:hover   { background: rgba(217,95,95,.1); }
    .act.del    { border-color: rgba(217,95,95,.4);  color: var(--red); }
    .act.del:hover    { background: rgba(217,95,95,.1); }
    .act.resume { border-color: rgba(77,179,106,.4); color: var(--grn); }
    .act.resume:hover { background: rgba(77,179,106,.1); }
  </style>
</head>
<body>
  <div id="err"></div>
  <header>
    <div id="dot"></div>
    <nav class="top-tabs"><a class="top-tab active" href="/">runs</a><a class="top-tab" href="/reports/sprt">SPRT scores</a></nav>
    <div id="limits" class="limits-menu" hidden onclick="toggleLimitsMenu(event)"></div>
    <span id="coord"></span>
    <div id="aws-cost" class="limits-menu" hidden onclick="this.classList.toggle('open')"></div>
    <span id="ts">Loading…</span>
    <button id="inactive" class="top-btn" type="button" onclick="toggleInactiveRuns()" title="Show or hide paginated run history">history on</button>
    <button id="restart" class="top-btn" type="button" onclick="restartWeb(this)" title="Restart this web server process">restart</button>
    <button id="sound" class="top-btn" type="button" onclick="toggleSound()" title="Sound when a run starts, finishes or fails" aria-pressed="false">ding off</button>
  </header>
  <div id="runs"></div>
  <script>
    function esc(s) {
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    function attrEsc(s) {
      return esc(s).replace(/"/g, '&quot;');
    }

    function jsSingle(s) {
      return String(s)
        .replace(/\\/g, '\\\\')
        .replace(/'/g, "\\'")
        .replace(/\n/g, '\\n')
        .replace(/\r/g, '\\r');
    }

    function fmtRanges(vals) {
      const ints = (vals||[]).filter(v=>Number.isInteger(v)).sort((a,b)=>a-b);
      if (!ints.length) return (vals||[]).map(String).join(',');
      const parts=[]; let s=ints[0],p=ints[0];
      for(let i=1;i<ints.length;i++){
        if(ints[i]===p+1){p=ints[i];continue;}
        parts.push(s===p?`${s}`:`${s}-${p}`); s=p=ints[i];
      }
      parts.push(s===p?`${s}`:`${s}-${p}`);
      return parts.join(',');
    }

    function etaFromFields(fields) {
      const f = (fields||[]).find(f=>/^eta~?=/.test(String(f)));
      return f ? String(f).replace(/^eta~?=/, '') : null;
    }

    function runDescriptionText(description, hasComment) {
      if (hasComment) return '';
      return String(description || '')
        .replace(/^desc=/, '')
        .replace(/^Run\s+/, '')
        .trim();
    }

    function eloClass(value) {
      const n = parseFloat(String(value).replace(/%$/, ''));
      if (Number.isNaN(n) || n === 0) return ' elo-neu';
      return n > 0 ? ' elo-pos' : ' elo-neg';
    }

    function eloFieldClass(field) {
      const m = String(field).match(/^elo~?=(.*)$/i);
      return m ? eloClass(m[1]) : '';
    }

    function renderField(field) {
      const games = String(field).match(/^(games=)([^/]+)(\/.*)$/);
      if (games) {
        return `<span class="field field-games">${esc(games[1])}<span class="games-current">${esc(games[2])}</span>${esc(games[3])}</span>`;
      }
      const elo = String(field).match(/^(elo~?=)(.*)$/i);
      if (elo) {
        return `<span class="field field-elo">${esc(elo[1])}<span class="${eloClass(elo[2]).trim()}">${esc(elo[2])}</span></span>`;
      }
      const llr = String(field).match(/^(llr=)([^/]+)(.*)$/i);
      if (llr) {
        return `<span class="field field-llr">${esc(llr[1])}<span class="${eloClass(llr[2]).trim()}">${esc(llr[2])}</span>${esc(llr[3])}</span>`;
      }
      const key = String(field).split('=', 1)[0].toLowerCase();
      const semantic = ['ci', 'workers', 'speedup'].includes(key) ? ` field-${key}` : '';
      const title = key === 'speedup'
        ? ' title="Aggregate throughput divided by fastest calibrated active-process throughput."'
        : '';
      return `<span class="field${semantic}"${title}>${esc(field)}</span>`;
    }

    function mobileScoreStrip(fields, activeFields) {
      const all = [...(fields || []), ...(activeFields || [])].map(String);
      const find = name => all.find(field => field.toLowerCase().startsWith(name + '='));
      const value = name => {
        const field = find(name);
        return field ? field.slice(field.indexOf('=') + 1) : '';
      };
      const elo = value('elo') || value('elo~');
      const ci = value('ci');
      const llr = value('llr');
      if (!elo && !llr) return '';
      const llrCurrent = llr.split('/', 1)[0].trim();
      const los = value('los');
      const games = value('games');
      const eloValue = elo.replace(/^\+/, '');
      const ciValue = ci ? `±${ci}` : '';
      const losValue = los.replace(/%$/, '');
      return `<div class="mobile-score">`
        + `<span class="mobile-score-label">Elo</span>`
        + `<span class="mobile-score-label">CI</span>`
        + `<span class="mobile-score-label">LLR</span>`
        + `<span class="mobile-score-label">LOS</span>`
        + `<span class="mobile-score-label">Games</span>`
        + `<span class="mobile-score-value ${eloClass(elo).trim()}">${esc(eloValue || '—')}</span>`
        + `<span class="mobile-score-value">${esc(ciValue || '—')}</span>`
        + `<span class="mobile-score-value ${eloClass(llrCurrent).trim()}">${esc(llrCurrent || '—')}</span>`
        + `<span class="mobile-score-value">${esc(losValue || '—')}</span>`
        + `<span class="mobile-score-value games-current">${esc(games || '—')}</span>`
        + `</div>`;
    }

    function mobileLayout() {
      return Boolean(window.matchMedia && window.matchMedia('(max-width: 640px)').matches);
    }

    function fmtAge(s) {
      if (s < 0) return '';
      if (s < 60) return Math.round(s) + 's';
      if (s < 3600) return Math.floor(s/60) + 'm';
      return Math.floor(s/3600) + 'h' + String(Math.floor((s%3600)/60)).padStart(2,'0') + 'm';
    }

    function parseEtaStr(str) {
      if (!str || str === 'unknown') return null;
      let s = 0;
      const d = str.match(/(\d+)d/); if (d) s += parseInt(d[1]) * 86400;
      const h = str.match(/(\d+)h/); if (h) s += parseInt(h[1]) * 3600;
      const m = str.match(/(\d+)m/); if (m) s += parseInt(m[1]) * 60;
      const sec = str.match(/(\d+)s/); if (sec) s += parseInt(sec[1]);
      return s > 0 ? s : null;
    }

    function runEtaS(r) {
      let max=null;
      for(const t of (r.sections?.active?.tasks||[])){
        const e=remainingEtaS(t.progress_data);
        if(typeof e==='number'&&(max===null||e>max)) max=e;
      }
      return max;
    }

    function parseTimestampEpoch(value) {
      const text = String(value || '').trim();
      if (!text) return null;
      const parsed = Date.parse(text.replace(/([+-]\d{2})(\d{2})$/, '$1:$2'));
      if (Number.isFinite(parsed)) return parsed / 1000;
      return null;
    }

    function runNameEpoch(r) {
      const matches = [...String(r?.run || '').matchAll(/(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})?/g)];
      const m = matches[matches.length - 1];
      if (!m) return null;
      return new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), Number(m[5]), Number(m[6] || 0)).getTime() / 1000;
    }

    function runSortEpoch(r) {
      const created = parseTimestampEpoch(r?.created_at);
      if (created !== null) return created;
      const named = runNameEpoch(r);
      if (named !== null) return named;
      return 0;
    }

    // 0: active, 1: queued, 2: everything else.
    function runDashboardGroup(r) {
      const state = String(r?.state || '');
      if (state === 'current' || state === 'stopping') return 0;
      if (state === 'queued' || state === 'stalled') return 1;
      return 2;
    }

    // When an active run should finish; Infinity while its ETA is unknown.
    function runFinishEpoch(r, now = Date.now() / 1000) {
      const eta = parseEtaStr(etaFromFields(r?.display?.fields || r?.progress_fields)) ?? runEtaS(r);
      return typeof eta === 'number' ? now + eta : Infinity;
    }

    // The active run that finishes first on top. A run without an ETA yet is
    // above them (newest first): it has just started, and is mostly a short
    // one; a days-long training must not sit above it.
    function finishingFirst(a, b) {
      if (a.finish !== b.finish) return a.finish === Infinity ? -1 : b.finish === Infinity ? 1 : a.finish - b.finish;
      return b.epoch - a.epoch;
    }

    function orderDashboardRuns(runs) {
      const groups = [[], [], []];
      for (const run of (runs || [])) groups[runDashboardGroup(run)].push(run);
      // Finished runs: the one that finished last on top, like the history.
      const finishedEpoch = r => parseTimestampEpoch(r?.completed_at) ?? runSortEpoch(r);
      const newestFirst = (a, b) => finishedEpoch(b) - finishedEpoch(a)
        || String(b?.run || '').localeCompare(String(a?.run || ''));
      const now = Date.now() / 1000;
      groups[0] = groups[0]
        .map(run => ({run, finish: runFinishEpoch(run, now), epoch: runSortEpoch(run)}))
        .sort(finishingFirst)
        .map(item => item.run);
      groups[2].sort(newestFirst);
      // The queue on top, where it is seen, then the active runs, then the rest.
      return [groups[1], groups[0], groups[2]].flat();
    }

    // A finished run shows when it finished; a live one when it started.
    function runTiming(r, mobile = mobileLayout(), now = Date.now() / 1000) {
      const start = runSortEpoch(r);
      if (!start) return {when:'—', elapsed:'—', title:''};
      const end = parseTimestampEpoch(r?.completed_at);
      const pad = n => String(n).padStart(2, '0');
      const fmt = (epoch, short) => {
        const d = new Date(epoch * 1000);
        const clock = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
        return short ? clock : `${pad(d.getDate())} ${'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')[d.getMonth()]} ${clock}`;
      };
      const title = end !== null ? `completed ${fmt(end, false)}, started ${fmt(start, false)}` : `started ${fmt(start, false)}`;
      return {when:fmt(end ?? start, mobile), elapsed:fmtAge(Math.max(0, (end ?? now) - start)), title};
    }

    let soundEnabled = localStorage.getItem('forge.sound') === '1';
    let showInactiveRuns = localStorage.getItem('forge.showHistory') !== '0';
    let audioCtx = null;
    let activeJobKeys = null;
    const HIDDEN_RUNS_KEY = 'forge.hiddenRuns.v1';
    function loadHiddenRunNames() {
      try {
        const raw = localStorage.getItem(HIDDEN_RUNS_KEY);
        const items = raw ? JSON.parse(raw) : [];
        return new Set(Array.isArray(items) ? items.map(String) : []);
      } catch(e) {
        return new Set();
      }
    }
    const hiddenRunNames = loadHiddenRunNames();
    function saveHiddenRunNames() {
      try {
        if (hiddenRunNames.size) {
          localStorage.setItem(HIDDEN_RUNS_KEY, JSON.stringify([...hiddenRunNames]));
        } else {
          localStorage.removeItem(HIDDEN_RUNS_KEY);
        }
      } catch(e) {}
    }

    function updateSoundButton() {
      const btn = document.getElementById('sound');
      if (!btn) return;
      btn.classList.toggle('on', soundEnabled);
      btn.setAttribute('aria-pressed', soundEnabled ? 'true' : 'false');
      btn.textContent = soundEnabled ? 'notify on' : 'ding off';
    }

    function updateInactiveButton() {
      const btn = document.getElementById('inactive');
      if (!btn) return;
      btn.classList.toggle('on', showInactiveRuns);
      btn.setAttribute('aria-pressed', showInactiveRuns ? 'true' : 'false');
      btn.textContent = showInactiveRuns ? 'history on' : 'history off';
    }

    function toggleInactiveRuns() {
      showInactiveRuns = !showInactiveRuns;
      localStorage.setItem('forge.showHistory', showInactiveRuns ? '1' : '0');
      updateInactiveButton();
      if (showInactiveRuns && !historyData.loaded) loadHistory(0);
      else renderDashboard();
    }

    function runIsActive(r) {
      const state = String(r?.state || '');
      return state === 'current' || state === 'stopping' || state === 'queued' || state === 'stalled';
    }

    function ensureAudioContext() {
      const Audio = window.AudioContext || window.webkitAudioContext;
      if (!Audio) return null;
      if (!audioCtx) audioCtx = new Audio();
      if (audioCtx.state === 'suspended') audioCtx.resume().catch(()=>{});
      return audioCtx;
    }

    function toggleSound() {
      soundEnabled = !soundEnabled;
      localStorage.setItem('forge.sound', soundEnabled ? '1' : '0');
      playDing('done');  // lets the browser play sound from now on, and shows what to listen for
      updateSoundButton();
    }

    function playTone(ctx, at, from, to, length) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(from, at);
      osc.frequency.exponentialRampToValueAtTime(to, at + 0.08);
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(0.16, at + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + length - 0.02);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(at);
      osc.stop(at + length);
    }

    // [start, from Hz, to Hz, length]: a blip for a start, a rising chime for an end, a falling one for a failure.
    const SOUNDS = {
      start: [[0, 880, 1320, 0.2]],
      done: [[0, 784, 784, 0.5], [0.18, 1047, 1047, 0.6], [0.36, 1568, 1568, 1.2]],
      failed: [[0, 440, 440, 0.5], [0.25, 294, 294, 0.9]],
    };

    function playDing(sound = 'start') {
      if (!soundEnabled) return;
      const ctx = ensureAudioContext();
      if (!ctx) return;
      for (const [at, from, to, length] of SOUNDS[sound]) playTone(ctx, ctx.currentTime + at, from, to, length);
    }

    function runningJobKeys(data) {
      const keys = new Set();
      for (const run of (data.runs||[])) {
        const active = Number(run.sections?.active?.count || 0);
        if (active > 0) keys.add(String(run.run || ''));
      }
      return keys;
    }

    function notifyStartedJobs(data, quiet = false) {
      const next = runningJobKeys(data);
      if (activeJobKeys === null) {
        activeJobKeys = next;
        return;
      }
      let started = 0;
      for (const key of next) {
        if (!activeJobKeys.has(key)) started += 1;
      }
      activeJobKeys = next;
      if (started > 0 && !quiet) playDing();
    }

    let watchedRuns = null;        // runs, and speed runs, that were active at the last refresh
    const endedRuns = new Map();   // ended, outcome not seen yet: name -> refreshes left to look for it

    // Play a sound when a run ends by itself or is stopped; a deleted run just disappears.
    async function notifyFinishedRuns(data) {
      const states = new Map((data.runs || []).map(run => [String(run.run || ''), String(run.state || '')]));
      const active = new Set((data.runs || []).filter(runIsActive).map(run => String(run.run || '')));
      for (const speed of (data.speed_runs || [])) {
        const name = `speed ${speed.name}`;
        const state = String(speed.status || '');
        states.set(name, state);
        if (state === 'running' || state === 'starting') active.add(name);
      }
      for (const name of (watchedRuns || [])) if (!active.has(name)) endedRuns.set(name, 12);
      watchedRuns = active;
      for (const name of active) endedRuns.delete(name);
      if (!endedRuns.size) return false;
      if ([...endedRuns.keys()].some(name => !states.has(name))) {
        // A finished run leaves the status for the history.
        try {
          const res = await fetch('/api/history?page=0&limit=10', {cache:'no-store', signal: AbortSignal.timeout(STATUS_TIMEOUT_MS)});
          for (const run of ((await res.json()).runs || [])) {
            const name = String(run.run || '');
            if (!states.has(name)) states.set(name, String(run.state || ''));
          }
        } catch(e) {}
      }
      let sound = null;
      for (const [name, left] of [...endedRuns]) {
        const state = states.get(name);
        if (state === 'failed') sound = 'failed';
        else if (['done', 'stopped', 'cancelled'].includes(state)) sound = sound || 'done';
        if (state !== undefined || left <= 1) endedRuns.delete(name);
        else endedRuns.set(name, left - 1);
      }
      if (sound) playDing(sound);
      return Boolean(sound);
    }

    // UI state persistence
    const UI_STATE_KEY = 'forge.ui.v3';
    function clearOldHashState() {
      if (!location.hash) return;
      try {
        history.replaceState(null, document.title, location.pathname + location.search);
      } catch(e) {
        location.hash = '';
      }
    }
    function saveUiState() {
      try {
        localStorage.setItem(UI_STATE_KEY, JSON.stringify({o: openState, s: taskSort, c: taskColWidths}));
      } catch(e) {}
    }
    function loadUiState() {
      try {
        let raw = localStorage.getItem(UI_STATE_KEY);
        clearOldHashState();
        if (!raw) return;
        const st = JSON.parse(raw);
        if (st.o) Object.assign(openState, st.o);
        if (st.s) Object.assign(taskSort, st.s);
        if (taskSort.col === 'task') taskSort.col = 'shard';
        if (st.c) taskColWidths = st.c;
      } catch(e) { clearOldHashState(); }
    }

    // Column widths and sort state — persisted across refreshes
    let taskColWidths = null;
    let taskSort = {col: 'eta', dir: 1};

    const BASE_TASK_COLS = ['worker','label','shard','progress'];
    const FIELD_TASK_COLS = [
      {name: 'elo',  keys: ['elo','elo~','Elo']},
      {name: 'ci',   keys: ['ci','err','error','+/-','elo_ci']},
      {name: 'llr',  keys: ['llr','LLR']},
      {name: 'los',  keys: ['los','LOS']},
      {name: 'draw', keys: ['draw','DrawRatio','draw_ratio']},
    ];

    function sortByCol(col) {
      if (taskSort.col === col) taskSort.dir *= -1;
      else { taskSort.col = col; taskSort.dir = 1; }
      applySortToAllTables();
      saveUiState();
    }

    function applySortToAllTables() {
      document.querySelectorAll('.task-table').forEach(tbl => {
        const headers = [...tbl.querySelectorAll('.task-th')];
        const ci = headers.findIndex(th => th.dataset.col === taskSort.col);
        if (ci < 0) return;
        const byCol = (a, b) => {
          const av = a.cells[ci]?.dataset.sort ?? '';
          const bv = b.cells[ci]?.dataset.sort ?? '';
          const an = parseFloat(av), bn = parseFloat(bv);
          if (!isNaN(an) && !isNaN(bn)) return (an - bn) * taskSort.dir;
          return av.localeCompare(bv, undefined, {
            numeric: true,
            sensitivity: 'base',
          }) * taskSort.dir;
        };
        // One tbody per machine: its processes are sorted below its total.
        const groups = [...tbl.tBodies];
        groups.forEach(g =>
          [...g.rows].filter(r => !r.classList.contains('host-row')).sort(byCol).forEach(r => g.appendChild(r)));
        groups.sort((a, b) => byCol(a.rows[0], b.rows[0])).forEach(g => tbl.appendChild(g));
        tbl.querySelectorAll('.task-th').forEach((th, i) => {
          th.classList.toggle('sorted-asc',  i === ci && taskSort.dir ===  1);
          th.classList.toggle('sorted-desc', i === ci && taskSort.dir === -1);
        });
      });
    }

    function initResizableTables() {
      document.querySelectorAll('.task-table').forEach(tbl => {
        const colEls = tbl.querySelectorAll('col');
        if (taskColWidths) {
          taskColWidths.forEach((w, i) => { if (colEls[i]) colEls[i].style.width = w + 'px'; });
        }
        tbl.querySelectorAll('.col-resize').forEach((handle, col) => {
          handle.addEventListener('mousedown', e => {
            e.preventDefault();
            e.stopPropagation();
            handle.classList.add('active');
            const startX = e.clientX;
            const startW = colEls[col] ? colEls[col].offsetWidth : 80;
            const onMove = e => {
              const w = Math.max(20, startW + e.clientX - startX);
              document.querySelectorAll('.task-table col:nth-child('+(col+1)+')').forEach(c => c.style.width = w+'px');
              if (!taskColWidths) taskColWidths = [...colEls].map(c=>c.offsetWidth);
              taskColWidths[col] = w;
            };
            const onUp = () => {
              handle.classList.remove('active');
              document.removeEventListener('mousemove', onMove);
              document.removeEventListener('mouseup', onUp);
              saveUiState();
            };
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup', onUp);
          });
        });
      });
    }

    // Stable open-state memory: maps element id -> bool
    // null means "not yet seen" (use default), true/false means user has interacted
    const openState = {};

    function sid(run, section) {
      return 'sd_' + (run + '_' + section).replace(/[^a-zA-Z0-9]/g, '_');
    }
    function rbid(run) {
      return 'rb_' + run.replace(/[^a-zA-Z0-9]/g, '_');
    }

    function saveState() {
      const seen = new Set();
      document.querySelectorAll('.run-body, .section-detail').forEach(el => {
        if (!el.id) return;
        seen.add(el.id);
      });
      if (seen.size > 0) {
        for (const key of Object.keys(openState)) {
          // A machine between tasks has no rows; remember its state while its run is shown.
          const owner = key.startsWith('hp_') ? 'rb_' + key.slice(3).split('|')[0] : key;
          if (!seen.has(owner)) delete openState[key];
        }
      }
    }

    function resolveOpen(id, defaultOpen) {
      return id in openState ? openState[id] : defaultOpen;
    }

    function toggleId(id) {
      const el = document.getElementById(id);
      if (!el) return;
      const nowOpen = !el.classList.contains('open');
      el.classList.toggle('open', nowOpen);
      if (el.classList.contains('run-body')) {
        const run = el.closest('.run');
        if (run) run.classList.toggle('expanded', nowOpen);
      }
      openState[id] = nowOpen;
      const hdr = el.previousElementSibling;
      if (hdr) { const a = hdr.querySelector('.arrow'); if (a) a.classList.toggle('open', nowOpen); }
      saveUiState();
    }

    function hostRowId(run, host) {
      return rbid(run).replace(/^rb_/, 'hp_') + '|' + host;
    }

    function toggleHost(row) {
      if (hasTextSelection()) return;
      const group = row.parentElement;
      const open = group.classList.toggle('open');
      row.querySelector('.arrow').classList.toggle('open', open);
      row.setAttribute('aria-expanded', String(open));
      openState[group.dataset.host] = open;
      saveUiState();
    }

    function toggleRunHeader(event, id) {
      if (event.defaultPrevented) return;
      if (event.target.closest('button,a,input,select,textarea,.arrow')) return;
      if (hasTextSelection()) return;
      toggleId(id);
    }

    function hasTextSelection() {
      const selection = window.getSelection && window.getSelection();
      return !!(selection && !selection.isCollapsed && String(selection).trim());
    }

    function selectElementText(element) {
      const selection = window.getSelection && window.getSelection();
      if (!selection) return;
      const range = document.createRange();
      range.selectNodeContents(element);
      selection.removeAllRanges();
      selection.addRange(range);
    }
    let selectionGesture = false;
    let selectionDeferredSince = null;
    function shouldDeferRefreshForSelection() {
      const deferring = selectionGesture || hasTextSelection();
      if (!deferring) {
        selectionDeferredSince = null;
        return false;
      }
      if (selectionDeferredSince == null) selectionDeferredSince = Date.now();
      // Don't clobber a user's in-progress selection, but don't let a
      // forgotten/stale selection freeze the live view indefinitely either.
      return (Date.now() - selectionDeferredSince) < 15000;
    }

    function makeSection(run, section, titleHtml, titleCls, detailHtml, defaultOpen) {
      const id = sid(run, section);
      const open = resolveOpen(id, defaultOpen);
      const help = {
        graphs: 'Progress and result history reported by this run.',
        commands: 'Commands that created or can reproduce this run.',
        active: 'Worker processes currently executing tasks for this run.',
        workers: 'Worker processes assigned to this run but not currently executing a task.',
        unassigned: 'Configured workers that are not participating in this run.',
        pending: 'Tasks that have not yet been claimed by a worker.',
        fail: 'Tasks that ended in failure and may need to be resumed or inspected.',
        limits: 'Hosts this run uses below their capacity, and why.',
      }[section] || '';
      const helpAttrs = help ? ` title="${attrEsc(help)}" aria-label="${attrEsc(help)}"` : '';
      return `<div class="section">
        <div class="section-hdr" tabindex="0"${helpAttrs} onclick="toggleId('${id}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();toggleId('${id}')}">
          <span class="arrow${open?' open':''}">&#9654;</span>
          <span class="section-title ${titleCls||''}">${titleHtml}</span>
        </div>
        <div class="section-detail${open?' open':''}" id="${id}">${detailHtml}</div>
      </div>`;
    }

    function fmtEta(s) {
      if (s == null || s < 0) return '';
      if (s < 60)   return Math.round(s) + 's';
      if (s < 3600) { const m=Math.floor(s/60),r=Math.round(s%60); return `${m}m${String(r).padStart(2,'0')}s`; }
      if (s < 86400) { const h=Math.floor(s/3600),m=Math.floor((s%3600)/60); return `${h}h${String(m).padStart(2,'0')}m`; }
      const d=Math.floor(s/86400),h=Math.floor((s%86400)/3600); return `${d}d${String(h).padStart(2,'0')}h`;
    }

    // When a run ends: "16:58" today, "tomorrow 03:10" within a day, "Sun 20 Dec 16:58" further out.
    function fmtCompletionTime(remainingS, now = Date.now()) {
      const end = new Date(now + remainingS * 1000);
      const hm = end.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
      if (end.toDateString() === new Date(now).toDateString()) return hm;
      if (remainingS < 86400) return `tomorrow ${hm}`;
      const day = end.toLocaleDateString([], {weekday: 'short', day: 'numeric', month: 'short'}).replace(/,/g, '');
      return `${day} ${hm}`;
    }

    function fmtRunEta(remainingS) {
      return `ETA: ${fmtCompletionTime(remainingS)} · in ${fmtEta(remainingS)}`;
    }

    function progressEtaFromRate(pd) {
      if (!pd || typeof pd.done !== 'number' || typeof pd.total !== 'number') return null;
      if (pd.total <= 0 || pd.done >= pd.total) return null;
      if (typeof pd.rate !== 'number' || pd.rate <= 0) return null;
      return Math.max(0, (pd.total - pd.done) / pd.rate);
    }

    function remainingEtaS(pd) {
      if (!pd) return null;
      if (typeof pd.eta_s !== 'number') return progressEtaFromRate(pd);
      const base = lastFetchTime ?? Date.now()/1000;
      let remaining = pd.eta_s;
      if (typeof pd.eta_epoch === 'number') {
        remaining -= Math.max(0, base - pd.eta_epoch);
      }
      if (pd.eta_overdue && remaining <= 0) return null;
      return Math.max(0, remaining);
    }

    function fmtRate(r) {
      if (r == null || r <= 0) return '';
      if (r >= 100) return Math.round(r) + '/s';
      if (r >= 1) return r.toFixed(1) + '/s';
      if (r >= 0.01) return r.toFixed(2) + '/s';
      return r.toFixed(4) + '/s';
    }

    function firstProgressField(pd, keys) {
      const fields = pd?.fields || {};
      for (const key of keys) {
        if (fields[key] != null) return String(fields[key]);
      }
      return '';
    }

    function taskProgressText(t) {
      const pd = t.progress_data;
      if (!pd) return t.progress || '';
      const unit = pd.unit || 'items';
      if (typeof pd.done === 'number' && typeof pd.total === 'number') {
        return `${unit}=${pd.done}/${pd.total}`;
      }
      return t.progress || '';
    }

    function taskColumns(tasks) {
      const cols = BASE_TASK_COLS.slice();
      if ((tasks||[]).some(t => t.progress_data?.output != null)) cols.push('output');
      cols.push('rate');
      for (const field of FIELD_TASK_COLS) {
        if ((tasks||[]).some(t => firstProgressField(t.progress_data, field.keys))) {
          cols.push(field.name);
        }
      }
      cols.push('eta');
      return cols;
    }

    function taskCell(t, col) {
      const pd = t.progress_data;
      const field = FIELD_TASK_COLS.find(f => f.name === col);
      if (field) {
        const value = firstProgressField(pd, field.keys);
        if (field.name === 'elo') return `<span class="${eloClass(value).trim()}">${esc(value)}</span>`;
        return esc(value);
      }
      if (col === 'worker') {
        const hbTime = t.state==='stale' && pd?.eta_epoch!=null && pd?.eta_s!=null
          ? pd.eta_epoch - pd.eta_s : null;
        const stTag = t.state&&t.state!=='running'
          ? ` <span style="color:var(--dim);font-size:11px"${hbTime!=null?` data-hbt="${hbTime}"`:''}>[${esc(t.state)}${hbTime!=null?' '+fmtAge(Date.now()/1000-hbTime):''}]</span>` : '';
        return `${esc(t.worker_id||t.worker||'?')}${stTag}`;
      }
      if (col === 'label') return esc(t.label||'');
      if (col === 'shard' || col === 'task') return String(t.index);
      if (col === 'progress') return esc(taskProgressText(t));
      if (col === 'output') return esc(pd?.output!=null ? String(pd.output) : '');
      if (col === 'rate') return esc(fmtRate(pd?.rate));
      if (col === 'eta') {
        const etaSec = remainingEtaS(pd);
        const prefix = pd?.eta_estimate ? '~' : '';
        return etaSec!=null ? esc(prefix + fmtEta(etaSec)) : '';
      }
      return '';
    }

    function taskSortValue(t, col) {
      const pd = t.progress_data;
      const field = FIELD_TASK_COLS.find(f => f.name === col);
      if (field) {
        const value = firstProgressField(pd, field.keys);
        const number = parseFloat(value.replace(/%$/, ''));
        return value && !Number.isNaN(number) ? String(number) : value;
      }
      if (col === 'worker') return t.worker_id || t.worker || '';
      if (col === 'label') return t.label || '';
      if (col === 'shard' || col === 'task') return String(t.index);
      if (col === 'progress') return pd?.done ?? '';
      if (col === 'output') return pd?.output ?? '';
      if (col === 'rate') return pd?.rate ?? '';
      if (col === 'eta') return remainingEtaS(pd) ?? 1e9;
      return '';
    }

    function taskCellClass(col) {
      if (FIELD_TASK_COLS.some(f => f.name === col)) return 'td-output';
      if (col === 'worker') return 'td-worker';
      if (col === 'label') return 'td-label';
      if (col === 'shard' || col === 'task') return 'td-id';
      if (col === 'progress') return 'td-progress';
      if (col === 'output') return 'td-output';
      if (col === 'rate') return 'td-rate';
      if (col === 'eta') return 'td-eta';
      return '';
    }

    // Live ETA countdown — tick every second using eta_s relative to fetch time
    let lastFetchTime = null;
    function tickEtas() {
      if (lastFetchTime == null || shouldDeferRefreshForSelection()) return;
      const elapsed = Date.now() / 1000 - lastFetchTime;
      const now = Date.now() / 1000;
      document.querySelectorAll('[data-etas]').forEach(el => {
        const remaining = parseFloat(el.dataset.etas) - elapsed;
        const prefix = el.dataset.etaEstimate === '1' ? '~' : '';
        const formatted = el.classList.contains('run-completion')
          ? fmtRunEta(remaining) : prefix + fmtEta(remaining);
        el.textContent = remaining > 0 ? formatted : '—';
      });
      document.querySelectorAll('[data-hbt]').forEach(el => {
        const age = now - parseFloat(el.dataset.hbt);
        el.textContent = '[stale ' + fmtAge(age) + ']';
      });
    }
    setInterval(tickEtas, 1000);

    // "1,3,7-9", cut short when a machine has many; the tooltip has it all.
    function shortRanges(values, limit) {
      const text = fmtRanges(values);
      if (text.length <= limit) return text;
      const end = text.lastIndexOf(',', limit - 2);
      return (end > 0 ? text.slice(0, end) : text.slice(0, limit - 2)) + ',…';
    }

    const PROCESS_LIST_CHARS = 14;
    const SHARD_LIST_CHARS = 20;
    // Room for the longest usual value, in characters: the columns must not
    // move whenever a process comes or goes or a number gets a sign.
    const HOST_COL_CHARS = {
      shard: SHARD_LIST_CHARS, progress: 12, rate: 8, elo: 6, ci: 5, llr: 20, los: 5, draw: 5, eta: 7,
    };

    // One machine's processes as a single row.
    function hostTotal(tasks, sharedProgress, finished) {
      const data = tasks.map(t => t.progress_data).filter(Boolean);
      const sum = (rows, key) => {
        const values = rows.map(pd => pd[key]).filter(v => typeof v === 'number');
        return values.length ? values.reduce((a, b) => a + b, 0) : null;
      };
      const counted = data.filter(pd => typeof pd.done === 'number' && typeof pd.total === 'number');
      const units = new Set(counted.map(pd => pd.unit || 'items'));
      const etas = tasks.filter(t => remainingEtaS(t.progress_data) != null)
        .sort((a, b) => remainingEtaS(b.progress_data) - remainingEtaS(a.progress_data));
      const last = etas[0]?.progress_data;
      // A process has no rate until its first result; count it at its estimate.
      const rates = data.map(pd => ({rate: pd.rate > 0 ? pd.rate : pd.calibrated_rate}));
      const total = {output: sum(data, 'output'), rate: sum(rates, 'rate'), fields: finished?.fields || {}};
      if (finished) {
        // Short tasks report nothing until they end: show all it has done in the run.
        total.unit = finished.unit;
        total.done = finished.done;
      } else if (units.size === 1) {
        total.unit = [...units][0];
        // Every SPSA process reports the progress of the whole run.
        const best = counted.reduce((a, b) => b.done > a.done ? b : a);
        total.done = sharedProgress ? best.done : sum(counted, 'done');
        total.total = sharedProgress ? best.total : sum(counted, 'total');
      }
      const labels = new Set(tasks.map(t => t.label || ''));
      const states = {};
      tasks.forEach(t => { if (t.state && !['running', 'claimed'].includes(t.state)) states[t.state] = (states[t.state] || 0) + 1; });
      return {
        label: labels.size === 1 ? [...labels][0] : '',
        states: Object.entries(states).map(([state, n]) => `${n} ${state}`).join(', '),
        eta: last ? remainingEtaS(last) : null,
        etaEstimate: !!last?.eta_estimate,
        rateEstimate: data.some(pd => !(pd.rate > 0) && pd.calibrated_rate > 0),
        progress_data: total,
      };
    }

    function renderHostRow(host, tasks, cols, open, sharedProgress, finished, hostChars) {
      const total = hostTotal(tasks, sharedProgress, finished);
      const pd = total.progress_data;
      const numbers = tasks.map(t => Number(String(t.worker_id || '').match(/#(\d+)$/)?.[1] ?? 1));
      const shards = tasks.map(t => Number(t.index));
      const cell = {
        worker: [`<span class="arrow${open ? ' open' : ''}">&#9654;</span>${esc(host)}<span class="host-count">#[${esc(shortRanges(numbers, PROCESS_LIST_CHARS))}]`
          + `${total.states ? ` [${esc(total.states)}]` : ''}</span>`, host],
        label: [esc(total.label), total.label],
        shard: [esc(shortRanges(shards, SHARD_LIST_CHARS)), Math.min(...shards)],
        progress: [pd.unit ? esc(`${pd.unit}=${pd.done}` + (pd.total != null ? `/${pd.total}` : '')) : '', pd.done ?? ''],
        output: [pd.output != null ? esc(String(pd.output)) : '', pd.output ?? ''],
        rate: [pd.rate ? esc((total.rateEstimate ? '~' : '') + fmtRate(pd.rate)) : '', pd.rate ?? ''],
        eta: [total.eta != null ? esc((total.etaEstimate ? '~' : '') + fmtEta(total.eta)) : '', total.eta ?? 1e9],
      };
      for (const {name} of FIELD_TASK_COLS) {
        const value = pd.fields[name] ?? '';
        cell[name] = [name === 'elo' && value ? `<span class="${eloClass(value).trim()}">${esc(value)}</span>` : esc(value),
          value === '' || Number.isNaN(parseFloat(value)) ? value : parseFloat(value)];
      }
      const etaAttr = total.eta != null
        ? ` data-etas="${total.eta}"${total.etaEstimate ? ' data-eta-estimate="1"' : ''}` : '';
      return `<tr class="task-row host-row" tabindex="0" role="button" aria-expanded="${open}"`
        + ` title="${tasks.length} process${tasks.length === 1 ? '' : 'es'} on ${attrEsc(host)}: #${fmtRanges(numbers)}&#10;shards ${fmtRanges(shards)}&#10;`
        + (finished ? `Results of everything it has done in this run (${finished.finished_tasks} finished tasks)` : 'Totals of its current tasks')
        + `; eta is when the last current task finishes"`
        + ` onclick="toggleHost(this)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();toggleHost(this)}">`
        + cols.map(c => {
          const [html, sort] = cell[c] || ['', ''];
          // Arrow and "#[]" take the six extra; the last term is the cell's padding.
          const chars = c === 'worker' ? hostChars + PROCESS_LIST_CHARS + 6 : HOST_COL_CHARS[c];
          const width = chars ? ` style="min-width:calc(${chars}ch + 14px)"` : '';
          return `<td class="task-td ${taskCellClass(c)}"${width} data-sort="${attrEsc(String(sort))}"${c === 'eta' ? etaAttr : ''}>${html}</td>`;
        }).join('') + `</tr>`;
    }

    function renderTasks(tasks, run) {
      if (!tasks||!tasks.length) return '';
      const totals = run?.sections?.active?.hosts || {};
      const cols = taskColumns([...tasks, ...Object.values(totals).map(total => ({progress_data: total}))]);
      const cg = '<colgroup>' + cols.map(()=>'<col>').join('') + '</colgroup>';
      const thead = '<thead><tr>' + cols.map(c =>
        `<th class="task-th" data-col="${esc(c)}" onclick="sortByCol('${c}')">`
        + `<span class="sort-ind">${c}</span>`
        + `<span class="col-resize" onclick="event.stopPropagation()"></span></th>`
      ).join('') + '</tr></thead>';
      const taskRow = t => {
        const pd = t.progress_data;
        const etaSec  = remainingEtaS(pd);
        const etaAttr = etaSec!=null
          ? ` data-etas="${etaSec}"${pd?.eta_estimate?' data-eta-estimate="1"':''}`
          : '';
        return `<tr class="task-row">` + cols.map(c =>
          `<td class="task-td ${taskCellClass(c)}" data-sort="${esc(taskSortValue(t, c))}"${c==='eta'?etaAttr:''} onclick="selectElementText(this)">${taskCell(t, c)}</td>`
        ).join('') + `</tr>`;
      };
      const hosts = new Map();
      for (const t of tasks) {
        const host = String(t.worker_id || t.worker || '?').replace(/#\d+$/, '');
        if (!hosts.has(host)) hosts.set(host, []);
        hosts.get(host).push(t);
      }
      const sharedProgress = String(run?.kind || '').toLowerCase() === 'spsa';
      // Machines between tasks count too, so that they do not widen the column on return.
      const names = [...hosts.keys(), ...(run?.sections?.workers?.processes || [])
        .map(p => String(p.worker_id || p.worker || '').replace(/#\d+$/, ''))];
      const hostChars = Math.max(...names.map(name => name.length));
      const bodies = [...hosts].map(([host, own]) => {
        if (own.length === 1 && !totals[host]) return `<tbody>${taskRow(own[0])}</tbody>`;
        const id = hostRowId(String(run?.run || ''), host);
        const open = resolveOpen(id, false);
        return `<tbody class="host-group${open ? ' open' : ''}" data-host="${attrEsc(id)}">`
          + renderHostRow(host, own, cols, open, sharedProgress, totals[host], hostChars) + own.map(taskRow).join('') + `</tbody>`;
      }).join('');
      return `<table class="task-table">${cg}${thead}${bodies}</table>`;
    }

    const GRAPH_COLORS = ['var(--blu)', 'var(--yel)', 'var(--grn)', 'var(--red)', '#b58cff', '#50c9c3'];
    const GRAPH_W = 720;
    const GRAPH_H = 280;

    // A point keeps its sample time (t, unix seconds) so the crosshair can say when it was.
    function graphPointWithTime(p) {
      const point = {x: Number(p.x), y: Number(p.y)};
      const t = Number(p.t);
      if (Number.isFinite(t) && t > 0) point.t = t;
      return point;
    }

    function graphTimeText(point) {
      const t = Number(point?.t);
      if (!Number.isFinite(t) || t <= 0) return '';
      const when = new Date(t * 1000);
      const now = new Date();
      const pad = n => String(n).padStart(2, '0');
      const hm = `${pad(when.getHours())}:${pad(when.getMinutes())}`;
      if (when.toDateString() === now.toDateString()) return ` · ${hm}`;
      return ` · ${when.getFullYear()}-${pad(when.getMonth() + 1)}-${pad(when.getDate())} ${hm}`;
    }

    function graphPoints(series) {
      return (series?.points || [])
        .map(graphPointWithTime)
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y))
        .sort((a, b) => a.x - b.x);
    }

    function fmtGraphNumber(v) {
      const n = Number(v);
      if (!Number.isFinite(n)) return '';
      if (n === 0) return '0';
      const a = Math.abs(n);
      if (a >= 100) return n.toFixed(0);
      if (a >= 10) return n.toFixed(1);
      if (a >= 0.01) return n.toFixed(2);
      return n.toExponential(1);
    }

    function graphDomain(values, includeZero = false) {
      let min = Math.min(...values), max = Math.max(...values);
      if (includeZero) {
        min = Math.min(min, 0);
        max = Math.max(max, 0);
      }
      if (min === max) {
        const pad = Math.max(1, Math.abs(min) * 0.25);
        return [min - pad, max + pad];
      }
      if (min < 0 && max > 0) {
        const bound = Math.max(Math.abs(min), Math.abs(max));
        return [-bound * 1.08, bound * 1.08];
      }
      const span = max - min;
      const pad = span * 0.12;
      return [min - pad, max + pad];
    }

    function signedGraphSeries(name) {
      return ['balance', 'elo', 'llr'].includes(String(name || '').toLowerCase());
    }

    function graphSeriesName(name) {
      if (name && typeof name === 'object') return String(name.name || '').toLowerCase();
      return String(name || '').toLowerCase();
    }

    function graphNumberOption(series, names) {
      if (!series || typeof series !== 'object') return null;
      for (const name of names) {
        const value = Number(series[name]);
        if (Number.isFinite(value)) return value;
      }
      return null;
    }

    function graphScaleMode(series) {
      return String((series && typeof series === 'object' ? series.scale : '') || '').toLowerCase();
    }

    function graphColor(name, index) {
      const key = graphSeriesName(name);
      if (key === 'llr') return 'var(--yel)';
      if (key === 'elo') return 'var(--blu)';
      if (key === 'total') return 'var(--blu)';
      if (key === 'balance') return 'var(--grn)';
      if (key === 'wins') return 'var(--grn)';
      if (key === 'losses') return 'var(--red)';
      if (key === 'draws') return 'var(--blu)';
      if (key === 'games/s') return 'var(--blu)';
      return GRAPH_COLORS[index % GRAPH_COLORS.length];
    }

    function graphDisplayPoints(series, points) {
      const smooth = series && typeof series === 'object' && series.smooth !== undefined
        ? Boolean(series.smooth)
        : graphSeriesName(series) === 'elo';
      if (!points || !points.length) return points;
      const last = points.length - 1;
      return !smooth || points.length < 5
        ? points.map(point => ({...point}))
        : points.map((point, i) => {
          if (i === 0 || i === last) return {...point};
          let weighted = 0, weight = 0;
          const start = Math.max(0, i - 2);
          const end = Math.min(last, i + 2);
          for (let j = start; j <= end; j++) {
            const w = 3 - Math.abs(j - i);
            weighted += points[j].y * w;
            weight += w;
          }
          return {x: point.x, y: weighted / weight};
        });
    }

    function graphYDomain(name, values, extras = []) {
      const all = values.concat(extras).filter(Number.isFinite);
      if (!all.length) return [0, 1];
      if (graphSeriesName(name) === 'balance') return [-1, 1];
      const explicitMin = graphNumberOption(name, ['min', 'y_min']);
      const explicitMax = graphNumberOption(name, ['max', 'y_max']);
      if (Number.isFinite(explicitMin) && Number.isFinite(explicitMax) && explicitMax > explicitMin) {
        return [explicitMin, explicitMax];
      }
      if (graphSeriesName(name) === 'llr' && extras.length >= 2) {
        const bound = Math.max(...extras.map(v => Math.abs(v)).filter(Number.isFinite));
        if (Number.isFinite(bound) && bound > 0) return [-bound, bound];
      }
      const mode = graphScaleMode(name);
      if ((mode === 'symmetric' || (!mode && signedGraphSeries(name))) && mode !== 'linear') {
        const minBound = graphSeriesName(name) === 'elo' ? 8 : 0.15;
        const bound = Math.max(minBound, ...all.map(v => Math.abs(v)));
        return [-bound * 1.08, bound * 1.08];
      }
      const domain = graphDomain(all, false);
      if (Number.isFinite(explicitMin)) domain[0] = explicitMin;
      if (Number.isFinite(explicitMax)) domain[1] = explicitMax;
      return domain;
    }

    function graphYExtras(name, options = {}, points = []) {
      if (graphSeriesName(name) !== 'llr') return [];
      const bound = Number(options.llrBound);
      if (!Number.isFinite(bound) || bound <= 0) return [];
      return [-bound, bound];
    }

    function graphSeriesByName(series, name) {
      const key = graphSeriesName(name);
      return series.find(s => graphSeriesName(s.name) === key) || null;
    }

    function interpolatedGraphY(points, x) {
      if (!points || !points.length) return null;
      if (x <= points[0].x) return points[0].y;
      const last = points[points.length - 1];
      if (x >= last.x) return last.y;
      for (let i = 0; i < points.length - 1; i++) {
        const a = points[i], b = points[i + 1];
        if (x < a.x || x > b.x) continue;
        if (b.x === a.x) return b.y;
        const t = (x - a.x) / (b.x - a.x);
        return a.y + (b.y - a.y) * t;
      }
      return null;
    }

    function graphValueAt(points, x) {
      if (!points || !points.length) return null;
      const sorted = points
        .map(p => ({x: Number(p.x), y: Number(p.y)}))
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y))
        .sort((a, b) => a.x - b.x);
      if (!sorted.length || x < sorted[0].x) return null;
      return interpolatedGraphY(sorted, x);
    }

    function graphConfidenceAlignedPoints(points, ciPoints) {
      if (!points || points.length < 2 || !ciPoints || !ciPoints.length) return points;
      const firstCi = ciPoints
        .map(point => ({x: Number(point.x), y: Number(point.y)}))
        .filter(point => Number.isFinite(point.x) && Number.isFinite(point.y) && point.y > 0)
        .sort((a, b) => a.x - b.x)[0];
      if (!firstCi) return points;
      const stable = points.filter(point => Number(point.x) >= firstCi.x);
      const first = points[0];
      const origin = Number(first?.x) === 0 && Number(first?.y) === 0 ? first : null;
      const aligned = origin && firstCi.x > 0 ? [origin, ...stable] : stable;
      return aligned.length >= 2 ? aligned : points;
    }

    function graphConfidenceBandPoints(name, points, ciPoints, maxBandRadius = null, rawPoints = points) {
      if (!points || !points.length || !ciPoints || !ciPoints.length) return [];
      const sortedCi = ciPoints
        .map(p => ({x: Number(p.x), y: Number(p.y)}))
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y) && p.y > 0)
        .sort((a, b) => a.x - b.x);
      if (!sortedCi.length) return [];
      const ciByX = new Map(sortedCi.map(p => [String(p.x), p.y]));
      const bandScale = graphNumberOption(name, ['band_scale']) ?? 1.0;
      const scaledRadius = ci => {
        const scaled = ci * bandScale;
        return Number.isFinite(maxBandRadius) && maxBandRadius > 0
          ? Math.min(scaled, maxBandRadius)
          : scaled;
      };
      const firstCi = sortedCi[0];
      const firstRawX = Number(rawPoints?.[0]?.x);
      const originX = Number.isFinite(firstRawX) ? firstRawX : Number(points[0].x);
      const firstRadius = scaledRadius(firstCi.y);
      let radius = 0;
      let hasWidth = false;
      const band = points.map((p, index) => {
        const rawX = Number(rawPoints?.[index]?.x);
        const sampleX = Number.isFinite(rawX) ? rawX : p.x;
        if (index > 0 && sampleX < firstCi.x) {
          const span = firstCi.x - originX;
          const fraction = span > 0
            ? Math.max(0, Math.min(1, (sampleX - originX) / span))
            : 1;
          radius = firstRadius * fraction;
        } else if (index > 0) {
          const exact = ciByX.get(String(sampleX));
          const ci = Number(exact === undefined ? interpolatedGraphY(sortedCi, sampleX) : exact);
          if (Number.isFinite(ci) && ci > 0) {
            radius = scaledRadius(ci);
          }
        }
        hasWidth = hasWidth || radius > 0;
        return {x: p.x, lo: p.y - radius, hi: p.y + radius};
      });
      return hasWidth ? band : [];
    }

    function graphXTotal(graph) {
      const total = Number(graph?.x_total);
      return Number.isFinite(total) && total > 0 ? total : null;
    }

    function graphEarlyStop(run, series, target) {
      if ((run?.state || '') !== 'done' || !Number.isFinite(target) || target <= 0) return null;
      const reachedBound = series.some(item => {
        const last = item.rawPoints?.[item.rawPoints.length - 1];
        if (!last || !Number.isFinite(last.y)) return false;
        const min = Number(item.min), max = Number(item.max);
        return (Number.isFinite(min) && last.y <= min) || (Number.isFinite(max) && last.y >= max);
      });
      if (!reachedBound) return null;
      const observed = Math.max(...series.flatMap(item => item.rawPoints.map(point => point.x)));
      return Number.isFinite(observed) && observed > 0 && observed < target
        ? {observed, target}
        : null;
    }

    // The x-axis: a total N spans 0..N, "S:N" or {start: S, end: N} spans S..N.
    function graphXRange(xTotal) {
      let start = 0, end = xTotal;
      if (xTotal && typeof xTotal === 'object') {
        start = Number(xTotal.start) || 0;
        end = xTotal.end;
      } else if (String(xTotal ?? '').includes(':')) {
        [start, end] = String(xTotal).split(':').map(Number);
      }
      end = Number(end);
      return Number.isFinite(start) && Number.isFinite(end) && end > 0 ? {start, end} : null;
    }

    function graphXTotalAttr(xTotal) {
      const range = graphXRange(xTotal);
      if (!range) return '';
      return range.start ? `${range.start}:${range.end}` : String(range.end);
    }

    function graphScale(name, points, extras = [], w = GRAPH_W, h = GRAPH_H, xTotal = null) {
      const pad = 8;
      const xs = points.map(p => p.x);
      const ys = points.map(p => p.y);
      const dataMinX = Math.min(...xs), dataMaxX = Math.max(...xs);
      const range = graphXRange(xTotal);
      const minX = range ? Math.min(range.start, dataMinX) : dataMinX;
      const maxX = range ? Math.max(range.end, dataMaxX) : dataMaxX;
      const [minY, maxY] = graphYDomain(name, ys, extras);
      return {
        x: maxX === minX
          ? () => w / 2
          : x => pad + ((x - minX) / (maxX - minX)) * (w - pad * 2),
        y: maxY === minY
          ? () => h / 2
          : y => h - pad - ((y - minY) / (maxY - minY)) * (h - pad * 2),
      };
    }

    function graphY(name, values, y, extras = [], h = GRAPH_H) {
      const pad = 8;
      const [minY, maxY] = graphYDomain(name, values, extras);
      return maxY === minY
        ? h / 2
        : h - pad - ((y - minY) / (maxY - minY)) * (h - pad * 2);
    }

    function zeroLine(name, points, extras = [], w = GRAPH_W, h = GRAPH_H) {
      if (!signedGraphSeries(name) || !points || points.length < 2) return '';
      const y = graphY(name, points.map(p => p.y), 0, extras, h);
      return `<line class="graph-zero" x1="0" y1="${y.toFixed(1)}" x2="${w}" y2="${y.toFixed(1)}"></line>`;
    }

    function graphGridLines(name, points, extras = [], w = GRAPH_W, h = GRAPH_H) {
      if (!points || points.length < 2) return '';
      const values = points.map(p => p.y);
      const hLines = graphTicks(name, points, extras).map(v => {
        const y = graphY(name, values, v, extras, h);
        return `<line class="graph-grid" x1="0" y1="${y.toFixed(1)}" x2="${w}" y2="${y.toFixed(1)}"></line>`;
      });
      return hLines.join('');
    }

    function graphTicks(name, points, extras = []) {
      if (!points || points.length < 2) return [];
      if (graphSeriesName(name) === 'balance') {
        return [1, 0.75, 0.5, 0.25, 0, -0.25, -0.5, -0.75, -1];
      }
      const [minY, maxY] = graphYDomain(name, points.map(p => p.y), extras);
      return [1, 0.75, 0.5, 0.25, 0].map(fraction => minY + (maxY - minY) * fraction);
    }

    function graphAxisHtml(name, points, extras = []) {
      return graphTicks(name, points, extras).map(value => {
        const zero = signedGraphSeries(name) && Math.abs(value) < 1e-9;
        return `<span class="${zero ? 'zero' : ''}">${esc(fmtGraphValue(name, value))}</span>`;
      }).join('');
    }

    function graphXAxisHtml(points, xTotal = null) {
      if (!points || points.length < 2) return '';
      const xs = points.map(point => point.x);
      const range = graphXRange(xTotal);
      const minX = range ? Math.min(range.start, ...xs) : Math.min(...xs);
      const maxX = range ? Math.max(range.end, ...xs) : Math.max(...xs);
      return [0, 0.25, 0.5, 0.75, 1].map(fraction =>
        `<span>${esc(fmtGraphNumber(minX + (maxX - minX) * fraction))}</span>`
      ).join('');
    }

    function graphBoundLines(name, points, options = {}, w = GRAPH_W, h = GRAPH_H) {
      if (graphSeriesName(name) !== 'llr' || !points || points.length < 2) return '';
      const bound = Number(options.llrBound);
      if (!Number.isFinite(bound) || bound <= 0) return '';
      const values = points.map(p => p.y);
      const extras = graphYExtras(name, options, points);
      const [minY, maxY] = graphYDomain(name, values, extras);
      return [-bound, bound].filter(v => v >= minY && v <= maxY).map(v => {
        const y = graphY(name, values, v, extras, h);
        return `<line class="graph-bound" x1="0" y1="${y.toFixed(1)}" x2="${w}" y2="${y.toFixed(1)}"></line>`;
      }).join('');
    }

    function nearestGraphPoint(points, x) {
      if (!points || !points.length) return null;
      let best = points[0], bestDist = Math.abs(points[0].x - x);
      for (const point of points.slice(1)) {
        const distance = Math.abs(point.x - x);
        if (distance < bestDist) {
          best = point;
          bestDist = distance;
        }
      }
      return best;
    }

    function sparkPath(name, points, extras = [], w = GRAPH_W, h = GRAPH_H, xTotal = null) {
      if (!points || points.length < 2) return '';
      const scale = graphScale(name, points, extras, w, h, xTotal);
      const scaled = points.map(p => ({x: scale.x(p.x), y: scale.y(p.y)}));
      return scaledLinePath(scaled);
    }

    function scaledLinePath(scaled, move = true) {
      if (!scaled || !scaled.length) return '';
      let path = `${move ? 'M' : 'L'}${scaled[0].x.toFixed(1)},${scaled[0].y.toFixed(1)}`;
      for (const p of scaled.slice(1)) {
        path += ` L${p.x.toFixed(1)},${p.y.toFixed(1)}`;
      }
      return path;
    }

    function confidenceBandPath(name, points, band, extras = [], w = GRAPH_W, h = GRAPH_H, xTotal = null) {
      if (!band || band.length < 2) return '';
      const scale = graphScale(name, points, extras, w, h, xTotal);
      const clampY = y => Math.max(0, Math.min(h, y));
      const scaled = band.map(p => ({
        x: scale.x(p.x),
        upper: clampY(scale.y(p.hi)),
        lower: clampY(scale.y(p.lo)),
      }));
      return scaled.slice(1).map((current, index) => {
        const previous = scaled[index];
        return `M${previous.x.toFixed(1)},${previous.upper.toFixed(1)}`
          + ` L${current.x.toFixed(1)},${current.upper.toFixed(1)}`
          + ` L${current.x.toFixed(1)},${current.lower.toFixed(1)}`
          + ` L${previous.x.toFixed(1)},${previous.lower.toFixed(1)} Z`;
      }).join(' ');
    }

    function setGraphReadoutText(el, text) {
      const row = el.closest('.graph-row');
      const value = row?.querySelector?.('.graph-value');
      if (!value) return;
      value.textContent = text || value.dataset.default || value.textContent;
      value.classList.add('hover');
    }

    function clearGraphReadout(el) {
      const row = el.closest('.graph-row');
      const value = row?.querySelector?.('.graph-value');
      if (!value) return;
      value.textContent = value.dataset.default || value.textContent;
      value.classList.remove('hover');
      const label = el.closest('.graph-plot')?.querySelector?.('.graph-crosshair-readout');
      if (label) label.textContent = '';
    }

    function graphDataPoints(el, name) {
      try {
        return JSON.parse(el.getAttribute(name) || '[]')
          .map(graphPointWithTime)
          .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
      } catch {
        return [];
      }
    }

    function setGraphPointReadout(el, event) {
      const points = graphDataPoints(el, 'data-points');
      if (!points.length) return;
      const rawPoints = graphDataPoints(el, 'data-raw-points');
      const extras = graphDataPoints(el, 'data-extras').map(p => p.y);
      const overlayName = el.getAttribute('data-overlay-name') || '';
      const overlayPoints = graphDataPoints(el, 'data-overlay-points');
      const name = el.getAttribute('data-graph-name') || '';
      const xUnit = el.getAttribute('data-x-unit') || 'x';
      const xTotal = el.getAttribute('data-x-total') || null;
      const graphW = Number(el.getAttribute('data-graph-width')) || GRAPH_W;
      const graphH = Number(el.getAttribute('data-graph-height')) || GRAPH_H;
      const svg = el.closest('svg');
      const box = svg?.getBoundingClientRect?.();
      if (!box || box.width <= 0) return;
      const viewX = Math.max(0, Math.min(graphW, ((event.clientX - box.left) / box.width) * graphW));
      const scale = graphScale(name, points, extras, graphW, graphH, xTotal);
      let best = points[0], bestIndex = 0, bestDist = Infinity;
      for (const [index, point] of points.entries()) {
        const distance = Math.abs(scale.x(point.x) - viewX);
        if (distance < bestDist) {
          best = point;
          bestIndex = index;
          bestDist = distance;
        }
      }
      const x = scale.x(best.x);
      const y = scale.y(best.y);
      const rawBest = rawPoints[bestIndex] || (rawPoints.length ? nearestGraphPoint(rawPoints, best.x) : best);
      const overlay = overlayPoints.length && overlayName ? nearestGraphPoint(overlayPoints, rawBest.x) : null;
      const overlayText = overlay ? ` ${overlayName}=${fmtGraphValue(overlayName, overlay.y)}` : '';
      const ciValue = graphValueAt(graphDataPoints(el, 'data-ci-points'), rawBest.x);
      const ciText = graphSeriesName(name) === 'elo' && Number.isFinite(ciValue)
        ? ` ci=${fmtGraphNumber(ciValue)}`
        : '';
      const text = `${name}=${fmtGraphValue(name, rawBest.y)}${ciText}${overlayText} @ ${fmtGraphNumber(rawBest.x)} ${xUnit}${graphTimeText(rawBest)}`;
      const vLine = svg.querySelector('.graph-crosshair-v');
      const hLine = svg.querySelector('.graph-crosshair-h');
      if (vLine) {
        vLine.setAttribute('x1', x.toFixed(1));
        vLine.setAttribute('x2', x.toFixed(1));
      }
      if (hLine) {
        hLine.setAttribute('x1', Math.max(0, x - 8).toFixed(1));
        hLine.setAttribute('x2', Math.min(graphW, x + 8).toFixed(1));
        hLine.setAttribute('y1', y.toFixed(1));
        hLine.setAttribute('y2', y.toFixed(1));
      }
      const plot = el.closest('.graph-plot');
      const label = plot?.querySelector?.('.graph-crosshair-readout');
      if (label) {
        label.textContent = text;
        const px = x / graphW * box.width;
        const py = y / graphH * box.height;
        const width = label.getBoundingClientRect?.().width || 0;
        const left = Math.max(width / 2 + 2, Math.min(box.width - width / 2 - 2, px));
        const top = Math.max(2, Math.min(box.height - 16, py - 18));
        label.style.left = `${left}px`;
        label.style.top = `${top}px`;
      }
      setGraphReadoutText(el, text);
    }

    function graphHoverZones(name, points, extras = [], xUnit = 'x', w = GRAPH_W, h = GRAPH_H, xTotal = null, overlay = null, ci = null, rawPoints = null) {
      if (!points || points.length < 2) return '';
      const payload = attrEsc(JSON.stringify(points));
      const rawPayload = attrEsc(JSON.stringify(rawPoints || points));
      const extraPayload = attrEsc(JSON.stringify(extras.map(y => ({x: 0, y}))));
      const overlayPoints = overlay?.rawPoints || overlay?.points || [];
      const overlayPayload = attrEsc(JSON.stringify(overlayPoints));
      const overlayName = overlayPoints.length ? String(overlay.name || '') : '';
      const ciPayload = attrEsc(JSON.stringify(ci?.points || []));
      const totalAttr = graphXTotalAttr(xTotal);
      return `<g class="graph-crosshair">`
        + `<line class="graph-crosshair-line graph-crosshair-v" x1="0" y1="0" x2="0" y2="${h}"></line>`
        + `<line class="graph-crosshair-line graph-crosshair-h" x1="0" y1="0" x2="0" y2="0"></line>`
        + `</g>`
        + `<rect class="graph-hit" x="0" y="0" width="${w}" height="${h}" data-graph-name="${attrEsc(name)}" data-overlay-name="${attrEsc(overlayName)}" data-x-unit="${attrEsc(xUnit)}" data-x-total="${attrEsc(totalAttr)}" data-graph-width="${w}" data-graph-height="${h}" data-points="${payload}" data-raw-points="${rawPayload}" data-overlay-points="${overlayPayload}" data-ci-points="${ciPayload}" data-extras="${extraPayload}" onmouseenter="setGraphPointReadout(this,event)" onmousemove="setGraphPointReadout(this,event)" onmouseleave="clearGraphReadout(this)"></rect>`;
    }

    function setCombinedGraphPointReadout(el, event) {
      let series;
      try {
        series = JSON.parse(el.getAttribute('data-series') || '[]');
      } catch {
        return;
      }
      if (!Array.isArray(series) || !series.length) return;
      const primary = series[0];
      const points = (primary.points || []).map(p => ({x: Number(p.x), y: Number(p.y)}));
      if (!points.length) return;
      const allY = series.flatMap(s => (s.points || []).map(p => Number(p.y))).filter(Number.isFinite);
      const xTotal = el.getAttribute('data-x-total') || null;
      const graphW = Number(el.getAttribute('data-graph-width')) || GRAPH_W;
      const graphH = Number(el.getAttribute('data-graph-height')) || GRAPH_H;
      const svg = el.closest('svg');
      const box = svg?.getBoundingClientRect?.();
      if (!box || box.width <= 0) return;
      const scale = graphScale(primary.name, points, allY, graphW, graphH, xTotal);
      const viewX = Math.max(0, Math.min(graphW, ((event.clientX - box.left) / box.width) * graphW));
      let best = points[0], bestDist = Infinity;
      for (const point of points) {
        const distance = Math.abs(scale.x(point.x) - viewX);
        if (distance < bestDist) {
          best = point;
          bestDist = distance;
        }
      }
      let timeText = '';
      const values = series.map(s => {
        const raw = (s.rawPoints || s.points || []).map(graphPointWithTime);
        const point = raw.length ? nearestGraphPoint(raw, best.x) : null;
        if (point && !timeText) timeText = graphTimeText(point);
        return point ? `${s.name}=${fmtGraphValue(s.name, point.y)}/s` : '';
      }).filter(Boolean);
      const xUnit = el.getAttribute('data-x-unit') || 'records';
      const text = `${values.join(' · ')} @ ${fmtGraphNumber(best.x)} ${xUnit}${timeText}`;
      const x = scale.x(best.x);
      const vLine = svg.querySelector('.graph-crosshair-v');
      if (vLine) {
        vLine.setAttribute('x1', x.toFixed(1));
        vLine.setAttribute('x2', x.toFixed(1));
      }
      const plot = el.closest('.graph-plot');
      const label = plot?.querySelector?.('.graph-crosshair-readout');
      if (label) {
        label.textContent = text;
        const px = x / graphW * box.width;
        const width = label.getBoundingClientRect?.().width || 0;
        label.style.left = `${Math.max(width / 2 + 2, Math.min(box.width - width / 2 - 2, px))}px`;
        label.style.top = '4px';
      }
      setGraphReadoutText(el, text);
    }

    // Speed graph hover: the nearest round under the mouse, every host's gain at that round,
    // shown the way the SPRT graphs show it (crosshair line plus a readout above it).
    function setSpeedGraphReadout(el, event) {
      let series;
      try {
        series = JSON.parse(el.getAttribute('data-series') || '[]');
      } catch {
        return;
      }
      const svg = el.closest('svg');
      const box = svg?.getBoundingClientRect?.();
      if (!box || box.width <= 0) return;
      const w = Number(el.getAttribute('data-graph-width')) || GRAPH_W;
      const pad = Number(el.getAttribute('data-pad')) || 0;
      const xTotal = Math.max(1, Number(el.getAttribute('data-x-total')) || 1);
      const X = x => pad + (xTotal > 1 ? (Number(x) - 1) / (xTotal - 1) : 0) * (w - 2 * pad);
      const rounds = [...new Set(series.flatMap(s => (s.points || []).map(p => Number(p.x))))].filter(Number.isFinite);
      if (!rounds.length) return;
      const viewX = Math.max(0, Math.min(w, ((event.clientX - box.left) / box.width) * w));
      const round = rounds.reduce((best, r) => Math.abs(X(r) - viewX) < Math.abs(X(best) - viewX) ? r : best, rounds[0]);
      const values = series.map(s => {
        const point = (s.points || []).find(p => Number(p.x) === round);
        if (!point) return '';
        const y = Number(point.y);
        return `${s.name} ${y >= 0 ? '+' : ''}${y.toFixed(2)}%`;
      }).filter(Boolean);
      const text = `round ${round} · ${values.join(' · ')}`;
      const x = X(round);
      const vLine = svg.querySelector('.graph-crosshair-v');
      if (vLine) {
        vLine.setAttribute('x1', x.toFixed(1));
        vLine.setAttribute('x2', x.toFixed(1));
      }
      const label = el.closest('.graph-plot')?.querySelector?.('.graph-crosshair-readout');
      if (label) {
        label.textContent = text;
        const px = x / w * box.width;
        const width = label.getBoundingClientRect?.().width || 0;
        label.style.left = `${Math.max(width / 2 + 2, Math.min(box.width - width / 2 - 2, px))}px`;
        label.style.top = '4px';
      }
    }

    function graphCombinedHoverZones(series, xUnit, w, h, xTotal) {
      const payload = attrEsc(JSON.stringify(series.map(s => ({
        name: s.name,
        points: s.points,
        rawPoints: s.rawPoints || s.points,
      }))));
      const totalAttr = graphXTotalAttr(xTotal);
      return `<g class="graph-crosshair">`
        + `<line class="graph-crosshair-line graph-crosshair-v" x1="0" y1="0" x2="0" y2="${h}"></line>`
        + `</g>`
        + `<rect class="graph-hit" x="0" y="0" width="${w}" height="${h}" data-x-unit="${attrEsc(xUnit)}" data-x-total="${attrEsc(totalAttr)}" data-graph-width="${w}" data-graph-height="${h}" data-series="${payload}" onmouseenter="setCombinedGraphPointReadout(this,event)" onmousemove="setCombinedGraphPointReadout(this,event)" onmouseleave="clearGraphReadout(this)"></rect>`;
    }

    function fmtGraphValue(name, value) {
      const text = fmtGraphNumber(value);
      if (!text || !signedGraphSeries(name)) return text;
      return Number(value) > 0 ? `+${text}` : text;
    }

    function graphTextSources(r) {
      return []
        .concat(r?.display?.fields || [])
        .concat(r?.display?.active_fields || [])
        .concat([r?.status_line, r?.progress])
        .filter(Boolean)
        .map(String);
    }

    function llrBoundFromRun(r) {
      for (const text of graphTextSources(r)) {
        const match = text.match(/(?:^|\b)llr\s*=\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*\/\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))/i)
          || text.match(/(?:^|\b)LLR\s+[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*\/\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))/);
        if (match) {
          const bound = Math.abs(Number(match[1]));
          if (Number.isFinite(bound) && bound > 0) return bound;
        }
      }
      return null;
    }

    function graphRowHtml(s, options, graph, xTotal, bandSeries = null, overlaySeries = null) {
      const h = GRAPH_H;
      const rawPoints = s.rawPoints || s.points;
      const yExtras = graphYExtras(s.name, options, s.points);
      const [minY, maxY] = graphYDomain(s.name, s.points.map(p => p.y), yExtras);
      const bandMaxFraction = graphNumberOption(s, ['band_max_fraction']) ?? 0.30;
      const maxBandRadius = bandSeries ? (maxY - minY) * bandMaxFraction : null;
      const band = bandSeries ? graphConfidenceBandPoints(s, s.points, bandSeries.points || [], maxBandRadius, rawPoints) : [];
      const scaleExtras = yExtras.concat(band.flatMap(point => [point.lo, point.hi]));
      const path = sparkPath(s.name, s.points, scaleExtras, GRAPH_W, h, xTotal);
      const bandPath = confidenceBandPath(s.name, s.points, band, scaleExtras, GRAPH_W, h, xTotal);
      const grid = graphGridLines(s.name, s.points, scaleExtras, GRAPH_W, h);
      const zero = zeroLine(s.name, s.points, scaleExtras, GRAPH_W, h);
      const bounds = graphBoundLines(s.name, s.points, options, GRAPH_W, h);
      const hover = graphHoverZones(s.name, s.points, scaleExtras, graph?.x_unit || 'x', GRAPH_W, h, xTotal, overlaySeries, bandSeries, rawPoints);
      const last = rawPoints[rawPoints.length - 1]?.y;
      const lastX = rawPoints[rawPoints.length - 1]?.x;
      const lastValue = fmtGraphValue(s.name, last);
      const overlayLast = overlaySeries?.points?.[overlaySeries.points.length - 1]?.y;
      const overlayValue = overlaySeries ? fmtGraphValue(overlaySeries.name, overlayLast) : '';
      const overlayBound = overlaySeries && options.llrBound ? `/${fmtGraphNumber(options.llrBound)}` : '';
      const valueText = overlaySeries ? `${s.name} ${lastValue} · ${overlaySeries.name} ${overlayValue}${overlayBound}` : `${s.name} ${lastValue}`;
      const unit = graph?.x_unit ? ` ${graph.x_unit}` : '';
      const tooltip = `${valueText} at${unit} ${fmtGraphNumber(lastX)}`;
      const clipId = `graph-clip-${Math.random().toString(36).slice(2)}`;
      return `<div class="graph-row">`
        + `<span class="graph-axis">${graphAxisHtml(s.name, s.points, scaleExtras)}</span>`
        + `<span class="graph-plot">`
        + `<svg class="graph-live-hover" viewBox="0 0 ${GRAPH_W} ${h}" preserveAspectRatio="none" aria-label="${esc(tooltip)}">`
        + `<title>${esc(tooltip)}</title>`
        + `<defs><clipPath id="${clipId}"><rect x="0" y="0" width="${GRAPH_W}" height="${h}"></rect></clipPath></defs>`
        + grid
        + bounds
        + zero
        + `<g clip-path="url(#${clipId})">`
        + (bandPath ? `<path class="graph-band" d="${esc(bandPath)}"></path>` : '')
        + `<path class="graph-line" d="${esc(path)}" style="stroke:${esc(s.color)}"></path>`
        + `</g>`
        + hover
        + `</svg>`
        + `<span class="graph-x-axis">${graphXAxisHtml(s.points, xTotal)}</span>`
        + `<span class="graph-value" data-default="${attrEsc(valueText)}">${esc(valueText)}</span>`
        + `<span class="graph-crosshair-readout"></span>`
        + `</span>`
        + `</div>`;
    }

    function combinedGraphSeriesOrder(series) {
      const rank = name => {
        const key = graphSeriesName(name);
        if (key === 'total') return 0;
        if (key === 'wins') return 1;
        if (key === 'draws') return 2;
        if (key === 'losses') return 3;
        return 10;
      };
      return [...series].sort((a, b) => rank(a.name) - rank(b.name));
    }

    function combinedGraphLegendHtml(series, valueSuffix = '/s') {
      const ordered = combinedGraphSeriesOrder(series);
      return `<div class="graph-legend">` + ordered.map(s => {
        const raw = s.rawPoints || s.points;
        const latest = raw[raw.length - 1]?.y;
        const value = `${fmtGraphValue(s.name, latest)}${valueSuffix}`;
        return `<span class="graph-legend-item">`
          + `<span class="graph-legend-dot" style="background:${esc(s.color)}"></span>`
          + `<span class="graph-legend-name">${esc(s.name)}</span>`
          + `<span class="graph-legend-value">${esc(value)}</span>`
          + `</span>`;
      }).join('') + `</div>`;
    }

    function selfplaySummaryHtml(graph) {
      const stats = graph?.selfplay;
      if (!stats || typeof stats !== 'object') return '';
      const wins = Number(stats.wins), draws = Number(stats.draws), losses = Number(stats.losses);
      const drawPercent = Number(stats.draw_percent);
      if (![wins, draws, losses, drawPercent].every(Number.isFinite)) return '';
      return `<div class="graph-legend">`
        + `<span class="graph-legend-item">${esc(`WDL=${wins}/${draws}/${losses}`)}</span>`
        + `<span class="graph-legend-item">${esc(`draw=${fmtGraphNumber(drawPercent)}%`)}</span>`
        + `</div>`;
    }

    function graphCombinedRowHtml(series, graph, xTotal, options = {}) {
      const h = GRAPH_H;
      const orderedSeries = combinedGraphSeriesOrder(series);
      const primary = graphSeriesByName(orderedSeries, 'total') || orderedSeries[0];
      const plotted = options.plotAll ? orderedSeries : [primary];
      const allY = plotted.flatMap(s => s.points.map(point => point.y));
      const grid = graphGridLines(primary.name, primary.points, allY, GRAPH_W, h);
      const paths = plotted.map(s => {
        const path = sparkPath(primary.name, s.points, allY, GRAPH_W, h, xTotal);
        return `<path class="graph-line" d="${esc(path)}" style="stroke:${esc(s.color)}"></path>`;
      }).join('');
      const hover = graphCombinedHoverZones(plotted, graph?.x_unit || 'records', GRAPH_W, h, xTotal);
      const latestX = primary.rawPoints[primary.rawPoints.length - 1]?.x;
      const valueSuffix = options.valueSuffix ?? '/s';
      const valueText = plotted.map(s => {
        const raw = s.rawPoints || s.points;
        return `${s.name} ${fmtGraphValue(s.name, raw[raw.length - 1]?.y)}${valueSuffix}`;
      }).join(' · ');
      const clipId = `graph-clip-${Math.random().toString(36).slice(2)}`;
      return combinedGraphLegendHtml(orderedSeries, valueSuffix)
        + `<div class="graph-row">`
        + `<span class="graph-axis">${graphAxisHtml(primary.name, primary.points, allY)}</span>`
        + `<span class="graph-plot">`
        + `<svg class="graph-live-hover" viewBox="0 0 ${GRAPH_W} ${h}" preserveAspectRatio="none" aria-label="${esc(valueText)} at ${esc(fmtGraphNumber(latestX))} records">`
        + `<title>${esc(valueText)}</title>`
        + `<defs><clipPath id="${clipId}"><rect x="0" y="0" width="${GRAPH_W}" height="${h}"></rect></clipPath></defs>`
        + grid
        + `<g clip-path="url(#${clipId})">${paths}</g>`
        + hover
        + `</svg>`
        + `<span class="graph-x-axis">${graphXAxisHtml(primary.points, xTotal)}</span>`
        + `<span class="graph-value" data-default="${attrEsc(valueText)}">${esc(valueText)}</span>`
        + `<span class="graph-crosshair-readout"></span>`
        + `</span>`
        + `</div>`;
    }

    function graphCard(graph, title, run) {
      const options = {llrBound: llrBoundFromRun(run)};
      const allSeries = (graph?.series || [])
        .map((s, i) => {
          const rawPoints = graphPoints(s);
          return {
            name: s.name || '',
            color: graphColor(s.name, i),
            band_series: String(s.band_series || '').trim(),
            band_max_fraction: graphNumberOption(s, ['band_max_fraction']),
            band_scale: graphNumberOption(s, ['band_scale']),
            max: graphNumberOption(s, ['max', 'y_max']),
            min: graphNumberOption(s, ['min', 'y_min']),
            scale: String(s.scale || '').trim(),
            smooth: s.smooth,
            points: rawPoints,
            rawPoints,
          };
        })
        .filter(s => s.points.length >= 2
          || (String(run?.kind || '').toLowerCase() === 'selfplay'
            && graphSeriesName(s.name) === 'games/s'
            && s.points.length > 0));
      if (!allSeries.length) return '';
      const ciSeries = graphSeriesByName(allSeries, 'ci');
      const eloSeries = graphSeriesByName(allSeries, 'elo');
      const llrSeries = graphSeriesByName(allSeries, 'llr');
      if (eloSeries && ciSeries) {
        eloSeries.rawPoints = graphConfidenceAlignedPoints(eloSeries.rawPoints, ciSeries.rawPoints);
      }
      const configuredTotal = graphXTotal(graph);
      const earlyStop = graphEarlyStop(run, allSeries, configuredTotal);
      // A training resumed at superbatch 3231 of 4000 would sit at the far
      // right of a 0..4000 axis: its axis starts where this run started.
      const trainingKind = ['train', 'distributed-train'].includes(String(run?.kind || '').toLowerCase());
      const trainingStart = Math.min(...allSeries.flatMap(s => s.rawPoints.map(point => point.x)));
      const xTotal = trainingKind
        ? (configuredTotal ? {start: Number.isFinite(trainingStart) ? trainingStart : 0, end: configuredTotal} : null)
        : (earlyStop?.observed || configuredTotal);
      allSeries.forEach(s => {
        s.points = graphDisplayPoints(s, s.rawPoints);
      });
      const isLabelingGraph = Boolean(graphSeriesByName(allSeries, 'total'));
      const selfplayNames = new Set(allSeries.map(s => graphSeriesName(s.name)));
      const isSelfplayGraph = String(run?.kind || '').toLowerCase() === 'selfplay'
        || selfplayNames.has('balance')
        || (selfplayNames.has('wins') && selfplayNames.has('losses') && selfplayNames.has('draws'));
      const labelingSeries = isLabelingGraph ? allSeries : [];
      const isTrainingGraph = ['train', 'distributed-train'].includes(String(run?.kind || '').toLowerCase());
      const isSpsaGraph = String(run?.kind || '').toLowerCase() === 'spsa';
      const primary = eloSeries || allSeries.find(s => graphSeriesName(s.name) !== 'ci') || null;
      if (!primary) return '';
      const overlay = llrSeries && llrSeries !== primary ? llrSeries : null;
      const bandName = primary.band_series || (graphSeriesName(primary) === 'elo' ? 'ci' : '');
      const bandSeries = bandName ? graphSeriesByName(allSeries, bandName) : null;
      // A training graph shows its loss when the trainer logs one; a trainer
      // that logs only its speed (kpos/s) shows that.
      const hasLoss = Boolean(graphSeriesByName(allSeries, 'loss'));
      const genericSeries = !eloSeries && !llrSeries
        ? allSeries.filter(s => graphSeriesName(s.name) !== 'ci'
          && (!isTrainingGraph || !hasLoss || graphSeriesName(s.name) === 'loss'))
        : [primary];
      const balanceSeries = graphSeriesByName(allSeries, 'balance');
      const rows = isSelfplayGraph && balanceSeries
        ? selfplaySummaryHtml(graph) + graphRowHtml(balanceSeries, options, graph, xTotal)
        : isSelfplayGraph
        ? graphCombinedRowHtml(genericSeries, graph, xTotal, {plotAll: true, valueSuffix: ''})
        : isLabelingGraph
        ? graphCombinedRowHtml(labelingSeries, graph, xTotal)
        : isSpsaGraph
        ? graphCombinedRowHtml(genericSeries, graph, xTotal, {plotAll: true, valueSuffix: '%'})
        : genericSeries.map(s => s === primary
          ? graphRowHtml(s, options, graph, xTotal, bandSeries, overlay)
          : graphRowHtml(s, options, graph, xTotal)).join('');
      const graphTitle = isSelfplayGraph ? 'selfplay' : isLabelingGraph ? 'labeling' : isSpsaGraph ? 'parameter change, % of range' : title;
      const unit = isLabelingGraph
        ? ' · aggregate records/s over records scanned'
        : isSelfplayGraph
        ? ' · aggregate games/s over games completed'
        : (graph?.x_unit ? ` · x: ${graph.x_unit}` : '');
      const stopLabel = earlyStop ? ` · stopped at ${fmtGraphNumber(earlyStop.observed)} / ${fmtGraphNumber(earlyStop.target)}` : '';
      return `<div class="task-graph">`
        + `<div class="graph-title"><span class="graph-title-main">${esc(graphTitle + unit + stopLabel)}</span></div>`
        + rows
        + `</div>`;
    }

    function speedGraphHtml(graph) {
      const series = (graph?.series || []).map((s, i) => ({...s, color: s.color || GRAPH_COLORS[i % GRAPH_COLORS.length]}));
      const h = 200, w = GRAPH_W;
      const ys = series.flatMap(s => (s.points || []).map(p => Number(p.y))).filter(Number.isFinite);
      const lines = graph?.lines || [];
      const band = Array.isArray(graph?.band) ? graph.band.map(Number) : null;
      // A fixed -1%..+3% so points do not move as rounds come in; wider only if a value falls outside.
      const yMax = Math.max(3, ...ys.map(y => y + 0.1));
      const yMin = Math.min(-1, ...lines.map(l => Number(l.y) - 0.1), ...ys.map(y => y - 0.1));
      const xTotal = Math.max(1, Number(graph?.x_total) || 1);
      // Round 1 at the left edge, the last round at the right edge.
      const pad = 10;
      const X = x => pad + (xTotal > 1 ? (Number(x) - 1) / (xTotal - 1) : 0) * (w - 2 * pad);
      const Y = y => h - ((Number(y) - yMin) / (yMax - yMin)) * h;
      const parts = [];
      // Grid lines like the SPRT and SPSA graphs: top, middle of each half, bottom.
      for (const v of [yMax, yMax / 2, yMin / 2, yMin]) {
        parts.push(`<line class="graph-grid" x1="0" x2="${w}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"></line>`);
      }
      if (band && band.length === 2) {
        parts.push(`<rect class="graph-band" x="0" y="${Y(band[1])}" width="${w}" height="${Math.max(0, Y(band[0]) - Y(band[1]))}"></rect>`);
      }
      for (const line of lines) {
        const cls = line.style === 'dashed' ? 'graph-bound' : 'graph-grid';
        const style = line.style === 'dashed' ? ' style="opacity:.75;stroke-width:1"' : ' style="stroke:#7389a7;opacity:.9"';
        parts.push(`<line class="${cls}"${style} x1="0" x2="${w}" y1="${Y(line.y)}" y2="${Y(line.y)}"></line>`);
      }
      for (const s of series) {
        const pts = (s.points || []).filter(p => Number.isFinite(Number(p.y)));
        if (!pts.length) continue;
        const faded = ['waiting', 'timing', 'pending'].includes(String(s.state || ''));
        const opacity = faded ? ' opacity:.45;' : '';
        const d = pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join(' ');
        if (pts.length > 1) parts.push(`<path class="graph-line" d="${d}" style="stroke:${s.color};${opacity}"></path>`);
        const dots = pts.map(p => `M${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)} l0 0`).join(' ');
        parts.push(`<path d="${dots}" style="stroke:${s.color};stroke-width:7;stroke-linecap:round;fill:none;vector-effect:non-scaling-stroke;${opacity}"><title>${esc(s.name)}</title></path>`);
      }
      const ticks = Array.from({length: xTotal}, (_, i) =>
        `<span style="position:absolute;left:${(X(i + 1) / w * 100).toFixed(2)}%;transform:translateX(-50%)">${i + 1}</span>`).join('');
      const yTicks = [yMax, 0, ...lines.filter(l => Number(l.y) !== 0).map(l => Number(l.y)), yMin]
        .filter((v, i, all) => all.slice(0, i).every(o => Math.abs(Y(o) - Y(v)) >= 14))
        .map(v => `<span${v === 0 ? ' class="zero"' : ''} style="position:absolute;right:0;top:${(Y(v) / h * 100).toFixed(2)}%;transform:translateY(-50%)">${esc(fmtGraphNumber(Math.round(v * 100) / 100))}%</span>`).join('');
      const hoverPayload = attrEsc(JSON.stringify(series.map(s => ({name: s.name, points: s.points || []}))));
      const legend = series.map(s =>
        `<span class="graph-legend-item"><span class="graph-legend-dot" style="background:${s.color}"></span>`
        + `<span class="graph-legend-name">${esc(s.name)}</span>`
        + `<span class="graph-legend-value">${esc(s.label || '')}</span></span>`).join('');
      return `<div class="task-graph"><div class="graph-title"><span class="graph-title-main">${esc(graph?.title || 'speed gain, %')} · x: rounds</span></div>`
        + `<div class="graph-legend" style="margin-bottom:4px">${legend}</div>`
        + `<div class="graph-row">`
        + `<span class="graph-axis" style="height:${h}px;position:relative;padding:0">${yTicks}</span>`
        + `<span class="graph-plot" style="height:${h + 22}px">`
        + `<svg class="graph-live-hover" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="height:${h}px" aria-label="${attrEsc(graph?.title || 'speed gain, %')}">`
        + parts.join('')
        + `<g class="graph-crosshair"><line class="graph-crosshair-line graph-crosshair-v" x1="0" y1="0" x2="0" y2="${h}"></line></g>`
        + `<rect class="graph-hit" x="0" y="0" width="${w}" height="${h}" data-graph-width="${w}" data-pad="${pad}" data-x-total="${xTotal}" data-series="${hoverPayload}" onmouseenter="setSpeedGraphReadout(this,event)" onmousemove="setSpeedGraphReadout(this,event)" onmouseleave="clearGraphReadout(this)"></rect>`
        + `</svg>`
        + `<span class="graph-x-axis" style="position:relative;display:block">${ticks}</span>`
        + `<span class="graph-crosshair-readout"></span>`
        + `</span></div></div>`;
    }

    function renderSpeedRun(sr, historyRun = false) {
      // Laid out like an SPRT run card: a header with timing, badge and result fields that opens
      // to sections (graph, hosts, report).
      const now = Date.now() / 1000;
      const status = String(sr.status || '');
      const running = ['running', 'starting'].includes(status);
      const state = running ? 'current' : status === 'done' ? 'done' : status === 'cancelled' ? 'stopped' : 'failed';
      const stateLabel = running ? 'active' : status === 'done' ? 'completed' : status;
      const rId = rbid(`speed:${sr.name}`);
      const bodyOpen = resolveOpen(rId, running);
      const pad = n => String(n).padStart(2, '0');
      const created = Number(sr.created_epoch) || 0;
      const d = new Date(created * 1000);
      const start = `${pad(d.getDate())} ${'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')[d.getMonth()]} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
      const elapsed = fmtAge(Math.max(0, (Number(sr.finished_epoch) || now) - created));
      const eta = Number(sr.eta_epoch);
      const etaText = running ? (Number.isFinite(eta) && eta > 0 ? fmtRunEta(Math.max(0, eta - now)) : 'ETA: waiting for hosts') : '';
      const series = (sr.graph?.series || []).map((s, i) => ({...s, color: GRAPH_COLORS[i % GRAPH_COLORS.length]}));
      const verdict = sr.verdict?.verdict;
      const fields = [];
      // Colored like SPRT's elo/llr: the verdict by outcome, each host's gain by sign.
      const field = (key, value, cls) => `<span class="field">${esc(key)}=<span class="${cls}">${esc(value)}</span></span>`;
      if (verdict) {
        const cls = verdict === 'pass' ? 'elo-pos' : verdict === 'fail' ? 'elo-neg' : 'verdict-warn';
        fields.push(field('verdict', `${verdict}${running ? ' so far' : ''}`, cls));
      }
      for (const s of series) {
        if (s.mean == null) continue;
        const gain = `${Number(s.mean) >= 0 ? '+' : ''}${Number(s.mean).toFixed(2)}%`;
        fields.push(field(s.name, gain, Math.abs(Number(s.mean)) < 0.1 ? 'elo-neu' : eloClass(gain).trim()));
      }
      const done = series.reduce((n, s) => n + Number((s.progress || [0, 0])[0]), 0);
      const planned = series.reduce((n, s) => n + Number((s.progress || [0, 0])[1]), 0);
      if (planned) fields.push(`<span class="field">rounds=${done}/${planned}</span>`);
      const desc = `speed: ${sr.reference} vs ${sr.candidate}${sr.subject ? ' — ' + sr.subject : ''}`;
      const hdr = `
        <div class="run-hdr-top">
          <span class="arrow${bodyOpen ? ' open' : ''}" onclick="event.stopPropagation();toggleId('${rId}')">&#9654;</span>
          <span class="run-name">${esc(sr.name)}</span>
          <span class="run-timing"><span class="run-start" title="started">${esc(start)}</span>
          <span class="run-time-separator">·</span><span class="run-elapsed" title="elapsed">${esc(elapsed)}</span>
          ${etaText ? `<span class="run-time-separator">·</span><span class="run-completion" title="estimated completion">${esc(etaText)}</span>` : ''}</span>
          <span class="run-spacer"></span>
          <span class="badge ${state}">${esc(stateLabel)}</span>
        </div>
        <div class="run-meta"><span class="run-desc">${esc(desc)}</span>${sr.error ? `<span class="run-comment">${esc(sr.error)}</span>` : ''}</div>
        <div class="run-summary"><span class="run-fields">${fields.join(' &nbsp;')}</span></div>`;
      const hostRows = series.map(s => {
        const [hd, hp] = Array.isArray(s.progress) ? s.progress : [0, 0];
        const hostEta = Number(s.eta_epoch);
        const hostEtaText = running && ['timing', 'waiting', 'pending'].includes(String(s.state || '')) && Number.isFinite(hostEta) && hostEta > now
          ? ` · ETA ${fmtEta(hostEta - now)}` : '';
        const dot = (s.points || []).length
          ? `<span class="graph-legend-dot" style="display:inline-block;background:${s.color}"></span>`
          : `<span class="graph-legend-dot" style="display:inline-block;border:1px solid var(--dim)"></span>`;
        return `<div class="group-row">${dot} <span style="color:${s.color}">${esc(s.name)}</span> `
          + `<span class="run-desc">${hp ? `${hd}/${hp} rounds · ` : ''}${esc(s.label || '')}${hostEtaText}</span></div>`;
      }).join('');
      const sections = [];
      if (series.some(s => (s.points || []).length)) {
        sections.push(makeSection(rId, 'graphs', 'graphs', 'dim',
          `<div class="task-graphs">${speedGraphHtml({...sr.graph, series})}</div>`, running));
      }
      const commandRows = renderCommands(sr.commands);
      if (commandRows) sections.push(makeSection(rId, 'commands', 'commands', 'dim', commandRows, false));
      sections.push(makeSection(rId, 'hosts', `hosts: <b>${series.length}</b>`, running ? 'yel' : 'dim', hostRows, running));
      sections.push(makeSection(rId, 'report', 'report', 'dim',
        `<pre style="margin:4px 0 6px;white-space:pre-wrap;font-size:11px">${esc(sr.report || '')}</pre>`, false));
      return `<div class="run ${state}${historyRun ? ' history-run' : ''}${bodyOpen ? ' expanded' : ''}">
        <div class="run-hdr" onclick="toggleRunHeader(event,'${rId}')">${hdr}</div>
        <div class="run-body${bodyOpen ? ' open' : ''}" id="${rId}"><div class="run-tree">${sections.join('')}</div></div>
      </div>`;
    }

    function renderRunGraph(r) {
      const graph = graphCard(r.progress_graph, 'run trend', r);
      return graph ? `<div class="task-graphs">${graph}</div>` : '';
    }

    function renderGroups(groups) {
      return Object.entries(groups||{}).sort().map(([lbl, vals]) =>
        `<div class="group-row">${esc(lbl||'unlabeled')} [${Number(vals?.count ?? vals?.length ?? 0)}]: ${esc(vals?.ranges ?? fmtRanges(vals))}</div>`
      ).join('');
    }

    function renderWorkerProcesses(processes) {
      return (processes || []).map(process => {
        const state = String(process.state || 'unknown');
        const age = fmtAge(Number(process.state_age_s || 0));
        const detail = process.detail ? ` \u2014 ${esc(process.detail)}` : '';
        return `<div class="group-row" onclick="selectElementText(this)">${esc(process.worker_id || process.worker || '?')} [${esc(state)}] ${esc(age)}${detail}</div>`;
      }).join('');
    }

    function renderUnassignedWorkers(workers) {
      const hosts = (workers || []).map(worker => {
        const utilization = String(worker.utilization || '100%');
        return esc(worker.host || '?') + (utilization === '100%' ? '' : ` (${esc(utilization)})`);
      });
      return hosts.length ? `<div class="group-row" onclick="selectElementText(this)">${hosts.join(', ')}</div>` : '';
    }

    function awsCostHtml(cost) {
      const day = epoch => new Date(epoch * 1000).toLocaleDateString('en-GB', {day: 'numeric', month: 'short'});
      const usd = value => `${dollars(value)}$`;
      const row = (when, name, value) => `<div class="cost-row"><span class="cost-when">${esc(when)}</span>`
        + `<span class="cost-run">${esc(name)}</span><span class="cost-usd">${esc(value)}</span></div>`;
      const shown = cost.runs.slice(0, 20), rest = cost.runs.slice(20);
      return `<button class="top-btn limits-btn" type="button">cost: ${usd(cost.usd)}</button>`
        + `<div class="limits-pop"><div class="costs">`
        + row('', `AWS, last ${cost.days} days`, usd(cost.usd))
        + shown.map(run => row(day(run.started), run.run || 'AWS bill for the day', usd(run.usd))).join('')
        + (rest.length ? row('', `${rest.length} older`, usd(rest.reduce((sum, run) => sum + run.usd, 0))) : '')
        + `<div class="cost-note">${cost.paid == null ? 'Estimate, without VAT.'
          : `Billed so far: ${usd(cost.billed)}. Credits paid ${usd(cost.billed - cost.paid)}, you ${usd(cost.paid)}.`}</div></div></div>`;
    }

    function cloudUntilHtml(r, now = Date.now() / 1000) {
      if (r.cloud_until == null) return '';
      const until = Number(r.cloud_until);
      const text = until ? `AWS until ${fmtClock(until)} · in ${fmtEta(Math.max(0, until - now))}` : 'AWS until the run ends';
      return `<span class="run-time-separator">·</span><span class="run-elapsed" title="when the AWS workers are shut down">${esc(text)}</span>`;
    }

    function fmtClock(epoch) {
      return new Date(epoch * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
    }

    // toFixed alone rounds 0.35 down: it is stored as a little less.
    function dollars(value) {
      return (Math.round(Number(value) * 10 + 1e-6) / 10).toFixed(1);
    }

    // While machines run: what the whole run will cost at this price and ETA.
    function runCostHtml(r, etaSeconds = null, now = Date.now() / 1000) {
      const usd = Number(r.cloud_usd);
      let whole = '';
      if (r.cloud_until != null && r.cloud_usd_hour != null && etaSeconds != null) {
        const until = Number(r.cloud_until);
        const left = until ? Math.min(etaSeconds, Math.max(0, until - now)) : etaSeconds;
        whole = `/~${dollars(usd + Number(r.cloud_usd_hour) * left / 3600)}`;
      }
      if (r.cloud_usd == null || !Number.isFinite(usd)) return '';
      return `<span class="run-time-separator">·</span><span class="run-completion" title="${whole ? 'AWS cost now / whole run at this speed: ' : 'AWS: '}${attrEsc(r.cloud_cost || '')} (without VAT)">(${dollars(usd)}${whole}$)</span>${cloudUntilHtml(r)}`;
    }

    // The page is redrawn every few seconds: what is open or just asked for is kept here.
    let awsMenuOpen = '';
    let awsUsualHour = null;  // $ per hour of an earlier start of this size
    const awsAsked = {};

    function awsMenuHtml(r, runArg, now = Date.now() / 1000) {
      if (!['sprt', 'spsa'].includes(String(r.kind || '').toLowerCase())) return '';
      const running = r.cloud_until != null;
      const asked = awsAsked[r.run];
      if (asked && (now - asked.at > 240 || (asked.value === 'stop' ? !running : running && now - asked.at > 15))) delete awsAsked[r.run];
      const startPrice = seconds => awsUsualHour == null || seconds === Infinity ? ''
        : `<span title="estimate, from the price of the latest start of this size, without VAT">~${dollars(awsUsualHour * Math.min(seconds, r.full_eta_s ?? seconds) / 3600)}$</span>`;
      const price = seconds => !running ? startPrice(seconds) : r.cloud_usd_hour != null && r.full_eta_s != null
        ? `<span title="AWS cost of the whole run">~${dollars(Number(r.cloud_usd) + Number(r.cloud_usd_hour) * Math.min(seconds, r.full_eta_s) / 3600)}$</span>` : '';
      const item = (value, label, seconds, extra = '') =>
        `<button class="act${extra}" onclick="event.stopPropagation();awsCmd('${runArg}','${value}')"><span>${label}</span>${price(seconds)}</button>`;
      const items = [10, 20, 30, 40, 50, 60].map(m => item(String(m), `${m} min`, m * 60));
      items.push(item('done', 'until done', Infinity, running && !Number(r.cloud_until) ? ' chosen' : ''));
      if (running) items.push(`<button class="act stop" onclick="event.stopPropagation();awsCmd('${runArg}','stop')">stop now</button>`);
      const title = running ? 'when the AWS workers stop, counted from now; adds none' : 'start AWS workers for this long';
      return `<details class="actions-menu aws-menu"${awsMenuOpen === r.run ? ' open' : ''} onclick="event.stopPropagation()"
        ontoggle="awsMenuOpen = this.open ? '${runArg}' : (awsMenuOpen === '${runArg}' ? '' : awsMenuOpen)">
        <summary title="${title}">${awsAsked[r.run] ? `aws: ${esc(awsAsked[r.run].label)}…` : 'aws'}</summary><div class="actions-list">${items.join('')}</div></details>`;
    }

    async function awsCmd(run, value) {
      const label = value === 'stop' ? 'stopping' : value === 'done' ? 'until done' : `${value} min`;
      awsAsked[run] = {value, label, at: Date.now() / 1000};
      awsMenuOpen = '';
      document.querySelectorAll('.aws-menu[open]').forEach(menu => { menu.open = false; });
      let error = '';
      try {
        const res = await fetch('/api/cmd', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({run, cmd: 'aws', value}),
        });
        const data = await res.json();
        if (!data.ok) error = (data.stderr || data.error || 'command failed').trim();
      } catch(e) {
        error = e.message;
      }
      if (error) delete awsAsked[run];
      await refresh();
      if (error) {  // after refresh, which clears it
        document.getElementById('err').style.display = 'block';
        document.getElementById('err').textContent = error;
      }
    }

    document.addEventListener('click', () => {
      document.querySelectorAll('.aws-menu[open]').forEach(menu => { menu.open = false; });
    });

    // A launch that failed is news, unlike a host limit: shown without opening the list.
    function cloudProblems(limits) {
      return (limits || []).filter(text => String(text).includes('(cloud launch'))
        .map(text => ` — ${esc(text)}`).join('');
    }

    function renderLimits(limits) {
      return (limits || []).map(text =>
        `<div class="group-row" onclick="selectElementText(this)">${esc(text)}</div>`
      ).join('');
    }

    function commandDisplayText(command) {
      return String(command || '').replace(/\s+/g, ' ').trim();
    }

    function shellWords(text) {
      const words = [];
      let word = '';
      let quote = '';
      let escaped = false;
      for (const ch of String(text || '')) {
        if (escaped) {
          word += ch;
          escaped = false;
          continue;
        }
        if (ch === '\\') {
          word += ch;
          escaped = true;
          continue;
        }
        if (quote) {
          word += ch;
          if (ch === quote) quote = '';
          continue;
        }
        if (ch === '"' || ch === "'") {
          word += ch;
          quote = ch;
          continue;
        }
        if (/\s/.test(ch)) {
          if (word) {
            words.push(word);
            word = '';
          }
          continue;
        }
        word += ch;
      }
      if (word) words.push(word);
      return words;
    }

    function commandDisplayLines(command) {
      const words = shellWords(commandDisplayText(command));
      if (!words.length) return [];
      const lines = [];
      let current = [];
      for (const word of words) {
        if (word.startsWith('--') && current.length) {
          lines.push(current.join(' '));
          current = [word];
        } else {
          current.push(word);
        }
      }
      if (current.length) lines.push(current.join(' '));
      return lines.map((line, index) => {
        const prefix = index === 0 ? '' : '  ';
        const suffix = index + 1 < lines.length ? ' \\' : '';
        return prefix + line + suffix;
      });
    }

    function commandDisplayBlock(command) {
      const lines = commandDisplayLines(command);
      return lines.length ? lines.join('\n') : commandDisplayText(command);
    }

    function renderCommands(commands) {
      const rows = (commands || [])
        .filter(c => c && c.command)
        .map(c => {
          const label = c.label || 'task';
          const count = Number(c.count || 0);
          const suffix = count > 1 ? ` [${count}]` : '';
          return `<div class="cmd-row">`
            + `<div class="cmd-meta">${esc(label + suffix)}</div>`
            + `<pre class="cmd-line"><code>${esc(commandDisplayBlock(c.command))}</code></pre>`
            + `</div>`;
        }).join('');
      return rows ? `<div class="cmd-list">${rows}</div>` : '';
    }

    function renderChips(str) {
      return '<div class="ws-chips">' + (str||'').split(' ').filter(Boolean).map(tok => {
        const elo = eloFieldClass(tok);
        const hi = tok.startsWith('speedup=') || tok.startsWith('output=') || tok.startsWith('elo=');
        return `<span class="chip${elo || (hi?' hi':'')}">${esc(tok)}</span>`;
      }).join(' ') + '</div>';
    }

    function runStoppedEarly(r, pending, fail, display) {
      if ((r.state || '') !== 'stopped') return false;
      const pendingCount = Number(pending?.count || r.pending || 0);
      if (pendingCount <= 0) return false;
      if (Number(r.done || 0) > 0 || Number(fail?.count || r.fail || 0) > 0) return true;
      return (display.fields || []).some(f => {
        const m = String(f).match(/^games=(\d+)\/\d+/);
        return m && Number(m[1]) > 0;
      });
    }

    function renderRun(r, historyRun=false) {
      const state  = r.state||'empty';
      const active  = r.sections?.active  || {count:0, tasks:[]};
      const workers = r.sections?.workers || {count:0, processes:[]};
      const unassigned = r.sections?.unassigned || {count:0, workers:[]};
      const pending = r.sections?.pending || {count:0, groups:{}};
      const fail    = r.sections?.fail    || {count:0, groups:{}};
      const display = r.display || {};
      const isCurrent = state === 'current' || state === 'stopping';

      const pct = display.progress_fraction != null
        ? (display.progress_fraction * 100).toFixed(1)
        : (r.tasks > 0 ? (r.done/r.tasks*100).toFixed(1) : 0);
      const etaSeconds = parseEtaStr(etaFromFields(display.fields));

      const rId = rbid(r.run);
      const bodyOpen = resolveOpen(rId, isCurrent);

      const nonEtaFields = (display.fields||[]).filter(f=>!/^eta~?=/.test(String(f)));
      const activeFields = display.active_fields || active.fields || [];
      const commentText = r.comment || '';
      const descText = runDescriptionText(display.description, Boolean(commentText));
      const timing = runTiming(r);
      const etaCompletion = isCurrent && etaSeconds != null ? fmtRunEta(etaSeconds) : '';
      const stoppedEarly = runStoppedEarly(r, pending, fail, display);
      const correction = r.correction && r.correction.kind ? r.correction : null;
      // A recounted or invalid SPRT result: marked, the reason on hover.
      const correctionField = correction
        ? `<span class="run-state corrected" title="${attrEsc(correction.title || '')}">${correction.kind === 'invalid' ? 'invalid' : 'recounted'}</span>`
        : '';
      const stateField = (stoppedEarly ? '<span class="run-state stopped-early">stopped</span>' : '') + correctionField;
      const stateLabel = state === 'current' ? 'active' : state === 'done' ? 'completed' : state;

      const actions = [];
      const runArg = attrEsc(jsSingle(r.run));
      const activeCount = Number(active.count || 0);
      const failCount = Number(fail.count || r.fail || 0);
      const inactiveFailed = state === 'failed' && activeCount === 0;
      if (String(r.kind || '').toLowerCase() === 'sprt') actions.push(`<a class="act" href="/reports/sprt" onclick="event.stopPropagation()">scores</a>`);
      if (state === 'current' || state === 'queued' || state === 'stalled') actions.push(`<button class="act stop"   onclick="event.stopPropagation();runCmd('${runArg}','stop',this)">stop</button>`);
      if (state === 'stopped' || state === 'stalled') actions.push(`<button class="act resume" onclick="event.stopPropagation();runCmd('${runArg}','resume',this)">resume</button>`);
      if (state === 'done') actions.push(`<button class="act" onclick="event.stopPropagation();runCmd('${runArg}','hide',this)">hide</button>`);
      if (state === 'done') actions.push(`<button class="act del" onclick="event.stopPropagation();runCmd('${runArg}','del',this)">del</button>`);
      if ((failCount > 0 && activeCount === 0) || inactiveFailed) actions.push(`<button class="act resume" onclick="event.stopPropagation();runCmd('${runArg}','resume',this)">resume</button>`);
      if ((failCount > 0 && activeCount === 0) || inactiveFailed) actions.push(`<button class="act del" onclick="event.stopPropagation();runCmd('${runArg}','del',this)">del</button>`);
      if (state === 'stopped' && activeCount === 0) actions.push(`<button class="act del" onclick="event.stopPropagation();runCmd('${runArg}','del',this)">del</button>`);
      const actionsMenu = actions.length ? `<details class="actions-menu" onclick="event.stopPropagation()">
        <summary>actions</summary><div class="actions-list">${actions.join('')}</div></details>` : '';

      // header — always visible
      const meta = descText || commentText ? `
        <div class="run-meta">
          ${descText ? `<span class="run-desc">${esc(descText)}</span>` : ''}
          ${commentText ? `<span class="run-comment">${esc(commentText)}</span>` : ''}
        </div>` : '';
      const hdr = `
        <div class="run-hdr-top">
          <span class="arrow${bodyOpen?' open':''}" onclick="event.stopPropagation();toggleId('${rId}')">&#9654;</span>
          <span class="run-name">${esc(r.run)}</span>
          <span class="run-timing"><span class="run-start" title="${attrEsc(timing.title)}">${esc(timing.when)}</span>
          <span class="run-time-separator">·</span><span class="run-elapsed" title="elapsed">${esc(timing.elapsed)}</span>
          ${etaCompletion ? `<span class="run-time-separator">·</span><span class="run-completion" title="estimated completion" data-etas="${etaSeconds}">${esc(etaCompletion)}</span>` : ''}${runCostHtml(r, isCurrent ? etaSeconds : null)}</span>
          <span class="run-spacer"></span>
          <div class="run-actions">${isCurrent ? awsMenuHtml(r, runArg) : ''}${actionsMenu}</div>
          <span class="badge ${state}">${stateLabel}</span>
        </div>
        ${meta}
        ${mobileScoreStrip(nonEtaFields, activeFields)}
        <div class="run-summary">
          ${stateField}
          <span class="run-fields">${nonEtaFields.map(renderField).join(' &nbsp;')}</span>
        </div>`;

      // body sections (no description here — it's in the header now)
      const sections = [];

      const runGraph = renderRunGraph(r);
      if (runGraph) {
        sections.push(makeSection(r.run, 'graphs',
          'graphs', 'dim',
          runGraph, isCurrent
        ));
      }

      const commandRows = renderCommands(r.commands);
      if (commandRows) {
        sections.push(makeSection(r.run, 'commands',
          'commands', 'dim',
          commandRows, false
        ));
      }

      // active
      if (active.count > 0) {
        const activeFieldText = activeFields.join(' ');
        const ws = display.active_summary_text ? renderChips(display.active_summary_text) : renderChips(activeFieldText);
        sections.push(makeSection(r.run, 'active',
          `active processes: <b>${active.count}</b>`, 'yel',
          ws + renderTasks(active.tasks, r), false
        ));
      }

      const inactiveWorkers = (workers.processes || []).filter(p => !p.active);
      if (inactiveWorkers.length > 0) {
        sections.push(makeSection(r.run, 'workers',
          `inactive processes: <b>${inactiveWorkers.length}</b>`, 'dim',
          renderWorkerProcesses(inactiveWorkers), false
        ));
      }

      if ((r.limits || []).length > 0) {
        sections.push(makeSection(r.run, 'limits',
          `limited: <b>${r.limits.length}</b>${cloudProblems(r.limits)}`, 'yel',
          renderLimits(r.limits), false
        ));
      }

      if (unassigned.count > 0) {
        sections.push(makeSection(r.run, 'unassigned',
          `unassigned workers: <b>${unassigned.count}</b>`, 'dim',
          renderUnassignedWorkers(unassigned.workers), false
        ));
      }

      // pending
      if (pending.count > 0) {
        sections.push(makeSection(r.run, 'pending',
          `pending: <b>${pending.count}</b>`, 'yel',
          renderGroups(pending.groups), false
        ));
      }

      // fail
      if (fail.count > 0) {
        sections.push(makeSection(r.run, 'fail',
          `fail: <b>${fail.count}</b>`, 'red',
          renderGroups(fail.groups), false
        ));
      }

      return `<div class="run ${state}${historyRun?' history-run':''}${stoppedEarly?' stopped-early':''}${bodyOpen?' expanded':''}">
        <div class="run-hdr" onclick="toggleRunHeader(event,'${rId}')">${hdr}</div>
        <div class="pbar-wrap"><div class="pbar-fill" style="width:${pct}%"></div></div>
        <div class="run-body${bodyOpen?' open':''}" id="${rId}"><div class="run-tree">${sections.join('')}</div></div>
      </div>`;
    }

    function removeRunCard(run) {
      hiddenRunNames.add(String(run));
      saveHiddenRunNames();
      const body = document.getElementById(rbid(run));
      const card = body?.closest?.('.run');
      if (!card) return null;
      const parent = card.parentNode;
      const next = card.nextSibling;
      card.remove();
      return {card, parent, next};
    }

    function restoreRunCard(run, removed) {
      hiddenRunNames.delete(String(run));
      saveHiddenRunNames();
      if (!removed?.card || !removed.parent) return;
      if (removed.next && removed.next.parentNode === removed.parent) {
        removed.parent.insertBefore(removed.card, removed.next);
      } else {
        removed.parent.appendChild(removed.card);
      }
    }

    async function runCmd(run, cmd, btn) {
      const oldText = btn.textContent;
      btn.disabled = true;
      btn.textContent = '…';
      const hidden = (cmd === 'del' || cmd === 'hide') ? removeRunCard(run) : null;
      try {
        const res = await fetch('/api/cmd', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({run, cmd}),
        });
        const data = await res.json();
        if (!data.ok) {
          document.getElementById('err').style.display = 'block';
          document.getElementById('err').textContent = (data.stderr || data.error || 'command failed').trim();
          btn.disabled = false;
          btn.textContent = oldText;
          restoreRunCard(run, hidden);
          return;
        }
      } catch(e) {
        document.getElementById('err').style.display = 'block';
        document.getElementById('err').textContent = e.message;
        btn.disabled = false;
        btn.textContent = oldText;
        restoreRunCard(run, hidden);
        return;
      }
      refresh();
    }

    async function restartWeb(btn) {
      const old = btn.textContent;
      btn.disabled = true;
      btn.textContent = 'restarting';
      try {
        const res = await fetch('/api/cmd', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({cmd: 'restart-web'}),
        });
        const data = await res.json();
        if (!data.ok) throw new Error((data.stderr || data.error || 'restart failed').trim());
        await waitForRestart();
      } catch(e) {
        btn.disabled = false;
        btn.textContent = old;
        document.getElementById('err').style.display = 'block';
        document.getElementById('err').textContent = e.message;
      }
    }

    async function waitForRestart() {
      const deadline = Date.now() + 20000;
      while (Date.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, 500));
        try {
          const res = await fetch('/api/status?restart=' + Date.now(), {cache: 'no-store'});
          if (res.ok) {
            location.reload();
            return;
          }
        } catch(e) {}
      }
      throw new Error('restart requested but server did not come back');
    }

    let refreshStarted = null;  // when the refresh under way began
    let refreshCount = 0;
    let statusData = {runs:[]};
    let historyData = {runs:[], page:0, pages:0, total:0, loaded:false};

    function historyNavHtml(position) {
      if (!showInactiveRuns || !historyData.loaded) return '';
      const pages = Math.max(1, Number(historyData.pages || 0));
      return `<div class="history-nav ${position}"><span class="history-label">history</span><button ${historyData.page<=0?'disabled':''} onclick="loadHistory(${historyData.page-1})">previous</button><span>${historyData.page+1} / ${pages}</span><button ${historyData.page+1>=historyData.pages?'disabled':''} onclick="loadHistory(${historyData.page+1})">next</button></div>`;
    }

    // Host limits as a table: worker, the limit, why, and until when.
    // Who set it and since when is in the row's tooltip.
    function hostLimitsHtml(rows, texts) {
      const clock = epoch => {
        const d = new Date(epoch * 1000);
        const hm = d.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
        return d.toDateString() === new Date().toDateString() ? hm
          : `${d.toLocaleDateString([], {day: '2-digit', month: 'short'})} ${hm}`;
      };
      const left = seconds => {
        const m = Math.max(0, Math.round(seconds / 60));
        return m >= 60 ? `${Math.floor(m / 60)}h${String(m % 60).padStart(2, '0')}m` : `${m}m`;
      };
      const reasonText = row => {
        const owner = String(row.owner || '');
        const run = owner.startsWith('run:') ? owner.slice(4) : '';
        let text = String(row.reason || '');
        // "taken by RUN [run:RUN]" says the run twice: once is enough.
        if (owner && !(run && text.includes(run))) text = text ? `${text} [${owner}]` : owner;
        const notes = [];
        if (row.set_aside) notes.push("set aside for the host's other limit");
        else if (row.soft) notes.push('soft');
        if (row.then) notes.push(`then ${row.then}`);
        return {text, notes: notes.join(', ')};
      };
      const cell = (cls, html, title = '') => `<span class="${cls}"${title ? ` title="${attrEsc(title)}"` : ''}>${html}</span>`;
      const now = Date.now() / 1000;
      const body = Array.isArray(rows) && rows.length
        ? rows.map(row => {
          const hosts = esc((row.hosts || []).join(', '));
          if (row.note) {
            return `<div class="limit-row">${cell('limit-host', hosts)}${cell('limit-amount', '')}`
              + `${cell('limit-reason', esc(row.note))}${cell('limit-until', '')}</div>`;
          }
          const since = Number(row.since_epoch), until = Number(row.until_epoch);
          const sinceText = Number.isFinite(since) && since > 0 ? clock(since) : String(row.since || '');
          const origin = [sinceText ? `since ${sinceText}` : '', row.by ? `by ${row.by}` : ''].filter(Boolean).join(' ');
          const amount = String(row.limit_text || row.limit || '').replace(/^limited to /, '');
          const reason = reasonText(row);
          const reasonHtml = esc(reason.text) + (reason.notes ? ` <span class="limit-note">(${esc(reason.notes)})</span>` : '');
          const untilText = Number.isFinite(until) && until > 0 ? `until ${clock(until)} (${left(until - now)})` : '';
          return `<div class="limit-row">`
            + cell('limit-host', hosts, origin)
            + cell(`limit-amount${row.paused ? ' paused' : ''}`, esc(amount), origin)
            + cell('limit-reason', reasonHtml, [reason.text, origin].filter(Boolean).join(' — '))
            + cell('limit-until', esc(untilText), origin)
            + `</div>`;
        }).join('')
        : (texts || []).map(text => `<div class="limit-row">${cell('limit-reason', esc(text))}</div>`).join('');
      if (!body) return '';
      return `<div class="limits">${body}</div>`;
    }

    // The worker limits live in the top bar: "limits N", the rows as a dropdown.
    function renderLimitsMenu(rows, texts) {
      const el = document.getElementById('limits');
      if (!el) return;
      const panel = hostLimitsHtml(rows, texts);
      const count = Array.isArray(rows) && rows.length ? rows.length : (texts || []).length;
      if (!panel) {
        el.hidden = true;
        el.classList.remove('open');
        el.innerHTML = '';
        el.dataset.html = '';
        return;
      }
      const html = `<button class="top-btn limits-btn" type="button" title="Workers running below their capacity, and why">limits <b>${count}</b> ▾</button>`
        + `<div class="limits-pop">${panel}</div>`;
      if (el.dataset.html !== html) {  // unchanged: leave it, so an open dropdown does not flicker
        el.innerHTML = html;
        el.dataset.html = html;
      }
      el.hidden = false;
    }

    function toggleLimitsMenu(event) {
      const el = document.getElementById('limits');
      if (!el || !event.target.closest('.limits-btn')) return;
      el.classList.toggle('open');
    }
    document.addEventListener('click', event => {
      const el = document.getElementById('limits');
      if (el && !el.contains(event.target)) el.classList.remove('open');
    });

    function renderDashboard() {
      if (shouldDeferRefreshForSelection()) return;
      saveState();
      const activeRuns = (statusData.runs || [])
        .filter(r => !hiddenRunNames.has(String(r.run || '')))
        .slice();
      const historyRuns = showInactiveRuns
        ? (historyData.runs || []).filter(r => !hiddenRunNames.has(String(r.run || '')))
        : [];
      const runsByName = new Map(activeRuns.map(run => [String(run.run || ''), run]));
      for (const run of historyRuns) {
        const name = String(run.run || '');
        if (name && !runsByName.has(name)) runsByName.set(name, run);
      }
      const orderedRuns = orderDashboardRuns([...runsByName.values()]);
      const liveRuns = orderedRuns.filter(run => runDashboardGroup(run) === 0);
      const queuedRuns = orderedRuns.filter(run => runDashboardGroup(run) === 1);
      const otherRuns = orderedRuns.filter(run => runDashboardGroup(run) === 2);
      const speedRuns = Array.isArray(statusData.speed_runs) ? statusData.speed_runs : [];
      // A finished speed run belongs in the history, like a finished SPRT run; only live ones on top.
      const speedLive = speedRuns.filter(sr => ['running', 'starting'].includes(String(sr.status || '')));
      const speedDone = speedRuns.filter(sr => !speedLive.includes(sr));
      // The queue on top, then every active run, the one that finishes first first.
      const activeParts = [
        ...liveRuns.map(run => ({finish: runFinishEpoch(run), epoch: runSortEpoch(run), html: renderRun(run, false)})),
        ...speedLive.map(sr => {
          const eta = Number(sr.eta_epoch);
          return {finish: Number.isFinite(eta) && eta > 0 ? eta : Infinity, epoch: Number(sr.created_epoch) || 0, html: renderSpeedRun(sr)};
        }),
      ].sort(finishingFirst).map(part => part.html);
      const parts = [
        ...queuedRuns.map(run => renderRun(run, false)),
        ...activeParts,
      ];
      const collapsedFailures = Array.isArray(statusData.collapsed_failures)
        ? statusData.collapsed_failures.map(String).filter(Boolean)
        : [];
      const hostLimits = Array.isArray(statusData.host_limits) ? statusData.host_limits.map(String) : [];
      renderLimitsMenu(statusData.host_limit_rows, hostLimits);
      if (collapsedFailures.length > 0) {
        const n = collapsedFailures.length;
        const failedRuns = collapsedFailures.map(run =>
          `<span><code>${esc(run)}</code> <button class="act del" title="Delete ${attrEsc(run)}" onclick="event.stopPropagation();runCmd('${jsSingle(run)}','del',this)">del</button></span>`
        ).join(' ');
        parts.unshift(`<div class="empty" style="color:var(--red)">failed: ${n} run${n===1?'':'s'} — ${failedRuns}</div>`);
      }
      if (showInactiveRuns && historyData.loaded) {
        parts.push(historyNavHtml('top'));
        if (historyData.page === 0 || !historyData.page) parts.push(...speedDone.map(sr => renderSpeedRun(sr, true)));
        parts.push(...otherRuns.map(run => renderRun(run, true)));
        if (historyData.pages > 1) parts.push(historyNavHtml('bottom'));
      } else {
        parts.push(...otherRuns.map(run => renderRun(run, true)));
      }
      if (!parts.length) {
        parts.push(statusData.loading ? '<div class="empty">loading Forge status...</div>'
          : !showInactiveRuns && historyData.total ? `<div class="empty">history hidden: ${historyData.total} runs — click “history off” to show them</div>`
          : '<div class="empty">no Forge runs found</div>');
      }
      document.getElementById('runs').innerHTML = parts.join('');
      initResizableTables();
      applySortToAllTables();
      saveUiState();
    }

    async function loadHistory(page=0, render=true) {
      try {
        const res = await fetch(`/api/history?page=${Math.max(0,page)}&limit=10`, {cache:'no-store', signal: AbortSignal.timeout(STATUS_TIMEOUT_MS)});
        if (!res.ok) throw new Error('history HTTP '+res.status);
        historyData = {...await res.json(), loaded:true};
        if (render) renderDashboard();
        return historyData;
      } catch(e) {
        document.getElementById('err').style.display = 'block';
        document.getElementById('err').textContent = 'History: '+e.message;
        return null;
      }
    }

    async function waitForHistoryRuns(runNames) {
      for (let attempt=0; attempt<20; attempt++) {
        const loaded = await loadHistory(0, false);
        const names = new Set((loaded?.runs || []).map(run => String(run.run || '')));
        if (runNames.every(run => names.has(run))) return;
        await new Promise(resolve => setTimeout(resolve, 250));
      }
    }

    const PAGE_VERSION = '__FORGE_PAGE_VERSION__';

    // A request that was under way when the computer slept may never end; it
    // must not keep the page from asking again.
    const STATUS_TIMEOUT_MS = 15000;

    const OLD_DATA_S = 30;  // the server's own data can be 20 s old
    const dataIsOld = () => lastFetchTime != null && Date.now() / 1000 - lastFetchTime > OLD_DATA_S;

    // Back at the page: a request from before must not hold up a new one, and
    // what is shown stays dimmed until it is new.
    function refreshOnReturn() {
      if (dataIsOld()) {
        document.getElementById('runs').style.opacity = '0.4';
        selectionDeferredSince = 0;  // text left selected does not hold this update up
      }
      if (refreshStarted != null && Date.now() - refreshStarted > 1000) refreshStarted = null;
      refresh();
    }

    async function refresh() {
      if (refreshStarted != null) return;
      refreshStarted = Date.now();
      const mine = ++refreshCount;
      try {
        const res = await fetch('/api/status', {cache: 'no-store', signal: AbortSignal.timeout(STATUS_TIMEOUT_MS)});
        if (!res.ok) throw new Error('HTTP '+res.status);
        const data = await res.json();
        if (mine !== refreshCount) return;
        const previousLiveRuns = new Set(
          (statusData.runs || []).map(run => String(run.run || '')));
        const currentLiveRuns = new Set(
          (data.runs || []).map(run => String(run.run || '')));
        const finishedRunNames = [...previousLiveRuns].filter(
          run => run && !currentLiveRuns.has(run));
        if (finishedRunNames.length && showInactiveRuns) {
          // A finished run moves to the history without a gap, but old data must go at once.
          if (dataIsOld()) loadHistory(0);
          else await waitForHistoryRuns(finishedRunNames);
          if (mine !== refreshCount) return;
        }
        if (data.page_version && data.page_version !== PAGE_VERSION) {
          location.reload();  // Forge was updated: load the new page, not just new data
          return;
        }
        statusData = data;
        document.getElementById('err').style.display = 'none';
        document.getElementById('dot').className = '';
        // "pwa-llm:/home/…/runs" shows as "pwa-llm"; the full path is in the tooltip.
        const coord = document.getElementById('coord');
        const coordinator = String(data.coordinator || '');
        coord.textContent = coordinator ? `coordinator: ${coordinator.split(':')[0]}` : '';
        coord.title = coordinator;
        awsUsualHour = data.aws_usd_hour ?? null;
        const cost = data.recent_cost;
        const costEl = document.getElementById('aws-cost');
        const costHtml = cost ? awsCostHtml(cost) : '';
        costEl.hidden = !cost;
        // Only when it changed: replacing it closes the box under the mouse.
        if (costEl.dataset.html !== costHtml) { costEl.dataset.html = costHtml; costEl.innerHTML = costHtml; }
        lastFetchTime = data.timestamp ?? Date.now()/1000;
        const lag = Math.round(Date.now()/1000 - lastFetchTime);
        document.getElementById('ts').textContent = new Date().toLocaleTimeString()
          + (lag > 2 ? ` (${lag}s lag)` : '');
        if (data.error) {
          document.getElementById('err').style.display = 'block';
          document.getElementById('err').textContent = data.error;
        }
        renderDashboard();
        document.getElementById('runs').style.opacity = '';
        if (!data.loading) notifyStartedJobs(data, await notifyFinishedRuns(data));
      } catch(e) {
        if (mine !== refreshCount) return;
        document.getElementById('dot').className = 'err';
        document.getElementById('err').style.display = 'block';
        document.getElementById('err').textContent = 'Error: '+e.message;
        document.getElementById('ts').textContent = 'failed '+new Date().toLocaleTimeString();
      } finally {
        if (mine === refreshCount) refreshStarted = null;
      }
    }

    loadUiState();
    updateInactiveButton();
    updateSoundButton();
    document.addEventListener('click', () => {
      if (soundEnabled) ensureAudioContext();
    }, {once: true});
    document.addEventListener('pointerdown', event => {
      if (event.button === 0 && event.target.closest('#runs')) selectionGesture = true;
    });
    document.addEventListener('pointerup', () => {
      setTimeout(() => { selectionGesture = false; }, 0);
    });
    window.addEventListener('blur', () => { selectionGesture = false; });
    refresh();
    if (showInactiveRuns) loadHistory(0);
    // A hidden tab asks for nothing; it catches up when it is shown again.
    setInterval(() => { if (!document.hidden) refresh(); }, 5000);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshOnReturn(); });
    window.addEventListener('focus', refreshOnReturn);
    window.addEventListener('pageshow', event => { if (event.persisted) refreshOnReturn(); });
  </script>
</body>
</html>"""

# The page's own version: a tab whose page is older than the server's reloads itself.
_PAGE_VERSION = hashlib.sha256(_HTML.encode()).hexdigest()[:12]
_HTML_BYTES = _HTML.replace("__FORGE_PAGE_VERSION__", _PAGE_VERSION).encode()

_SPRT_REPORT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Forge SPRT Scores</title>
  <link rel="icon" type="image/png" href="/favicon.png">
  <style>
    :root { --bg:#0e0e10; --bg2:#16161a; --bg3:#1e1e24; --text:#c8c8d2;
      --dim:#767680; --border:#2b2b32; --yel:#d4a822; --grn:#4db36a;
      --red:#d95f5f; --font:'SF Mono','JetBrains Mono','Fira Code',ui-monospace,monospace; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font:13px/1.4 var(--font); }
    header { height:39px; display:flex; align-items:center; gap:10px; padding:7px 14px;
      border-bottom:1px solid var(--border); position:sticky; top:0; background:var(--bg); z-index:2; }
    a { color:var(--dim); text-decoration:none; } a:hover { color:var(--text); }
    .top-tabs { display:flex; gap:3px; }
    .top-tab { padding:2px 7px; border-radius:4px; font-size:11px; }
    .top-tab:hover { background:var(--bg3); }
    .top-tab.active { color:var(--yel); background:rgba(212,168,34,.1); }
    #state { margin-left:auto; color:var(--dim); }
    main { padding:12px 14px 24px; }
    form { display:flex; align-items:end; gap:9px; flex-wrap:wrap; padding:10px;
      border:1px solid var(--border); border-radius:6px; background:var(--bg2); }
    label { display:grid; gap:3px; color:var(--dim); font-size:11px; }
    .verbose { display:flex; align-items:center; gap:5px; margin-left:14px; color:var(--dim); font-size:12px; cursor:pointer; }
    .verbose input { width:auto; margin:0; padding:0; }
    input,button { font:12px var(--font); color:var(--text); background:var(--bg3);
      border:1px solid var(--border); border-radius:4px; padding:5px 7px; }
    input { width:190px; } input.small { width:85px; }
    button { cursor:pointer; } button:hover,button.active { color:var(--yel); border-color:var(--yel); }
    .tabs { display:flex; gap:6px; margin:11px 0 7px; }
    .table-wrap { overflow:auto; border:1px solid var(--border); border-radius:6px; background:var(--bg2); }
    table { width:max-content; border-collapse:collapse; white-space:nowrap; background:var(--bg2); }
    th,td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--border); }
    th.num,td.num { text-align:right; font-variant-numeric:tabular-nums; }
    th { width:1%; color:var(--dim); font-size:11px; cursor:pointer; user-select:none; }
    td { cursor:text; }
    tbody tr:hover { background:var(--bg3); } tbody tr:last-child td { border-bottom:0; }
    td.pos { color:var(--grn); font-weight:600; } td.neg { color:var(--red); font-weight:600; }
    td.corrected { cursor:help; } td.corrected::after { content:"*"; color:var(--dim); }
    .empty { color:var(--dim); padding:18px; text-align:center; }
    @media(max-width:700px) { main { padding:8px; } input { width:155px; }
      form { gap:7px; } th,td { padding:5px 8px; } }
  </style>
</head>
<body>
  <header><nav class="top-tabs"><a class="top-tab" href="/">runs</a><a id="tab-scores" class="top-tab active" href="/reports/sprt">SPRT scores</a></nav><span id="state">loading…</span><label class="verbose"><input id="show-runs" type="checkbox">verbose</label></header>
  <main>
    <form id="filters">
      <label>candidate<input id="engine" value="__FORGE_SPRT_DEFAULT_ENGINE_FILTER__"></label>
      <label>candidate net<input id="candidate" value="*"></label>
      <label>reference<input id="reference-engine" value="__FORGE_SPRT_DEFAULT_REFERENCE_ENGINE__"></label>
      <label>reference net<input id="reference" placeholder="nn-*.nnue" value="__FORGE_SPRT_DEFAULT_REFERENCE_NET__"></label>
      <label>tc<input id="tc" placeholder="timed, 10+0.1,14+0.1, *,!8+2" value="__FORGE_SPRT_DEFAULT_TC__"></label>
      <label class="verbose" title="One row per net: its newest result, whichever engine played it"><input id="newest" type="checkbox">newest only</label>
      <label class="verbose" title="Also results older than 4 weeks"><input id="old" type="checkbox">older than 4 weeks</label>
    </form>
    <div class="table-wrap"><table><thead></thead><tbody></tbody></table></div>
  </main>
  <script>
    const state = {payload:null, sort:null, desc:false};
    const esc = value => String(value ?? '—').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    const label = name => String(name).replaceAll('_',' ');
    function params() {
      const p = new URLSearchParams({
        reference_net:document.querySelector('#reference').value,
        candidate_net:document.querySelector('#candidate').value,
        engine:document.querySelector('#engine').value,
        reference_engine:document.querySelector('#reference-engine').value,
        tc:document.querySelector('#tc').value,
        group_by:document.querySelector('#newest').checked ? 'net' : 'candidate',
        max_age_days:document.querySelector('#old').checked ? '0' : '28',
        limit:'1000'});
      if (document.querySelector('#show-runs').checked) p.set('verbose','1');
      return p;
    }
    function valueText(column,value) {
      if (value === null || value === undefined || value === '') return '—';
      if (typeof value === 'number' && ['elo','ci'].includes(column)) return value.toFixed(1);
      if (typeof value === 'number' && column === 'llr') return value.toFixed(2);
      return String(value);
    }
    function render() {
      const payload=state.payload;
      const columns=[...(payload?.columns||[])];
      if (document.querySelector('#show-runs').checked && !columns.includes('run')) columns.push('run');
      let rows=[...(payload?.rows||[])];
      if (state.sort) rows.sort((a,b) => {
        const x=a[state.sort], y=b[state.sort];
        const order = typeof x==='number' && typeof y==='number' ? x-y : String(x??'').localeCompare(String(y??''));
        return state.desc ? -order : order;
      });
      const numeric=new Set(columns.filter(c=>rows.some(row=>typeof row[c]==='number')));
      document.querySelector('thead').innerHTML='<tr>'+columns.map(c=>`<th class="${numeric.has(c)?'num':''}" data-column="${esc(c)}">${esc(label(c))}</th>`).join('')+'</tr>';
      document.querySelector('tbody').innerHTML=rows.length ? rows.map(row=>'<tr>'+columns.map(c=>{
        const n=typeof row[c]==='number', score=c==='elo' ? (row[c]>0?' pos':row[c]<0?' neg':'') : '';
        // A result recounted without some hosts: marked, the reason on hover.
        const corrected=c==='elo' && row.correction ? ' corrected' : '';
        const title=corrected ? ` title="${esc(row.correction).replace(/"/g,'&quot;')}"` : '';
        return `<td class="${n?'num':''}${score}${corrected}"${title}>${esc(valueText(c,row[c]))}</td>`;
      }).join('')+'</tr>').join('') : `<tr><td class="empty" colspan="${columns.length||1}">no matching results</td></tr>`;
      document.querySelectorAll('th').forEach(th=>th.onclick=()=>{
        const column=th.dataset.column;
        state.desc=state.sort===column ? !state.desc : false; state.sort=column; render();
      });
      document.querySelectorAll('tbody td').forEach(cell=>cell.onclick=()=>{
        const range=document.createRange(), selection=window.getSelection();
        range.selectNodeContents(cell); selection.removeAllRanges(); selection.addRange(range);
      });
    }
    async function load() {
      document.querySelector('#state').textContent='loading…';
      try {
        const p=params(); remember(p);
        const response=await fetch(`/api/reports/sprt/score?${p}`,{cache:'no-store'});
        const data=await response.json(); if(!response.ok) throw new Error(data.error||`HTTP ${response.status}`);
        state.payload=data; state.sort=null; render();
        document.querySelector('#state').textContent=`${data.rows.length} rows`;
      } catch(error) { document.querySelector('#state').textContent=error.message; }
    }
    document.querySelector('#filters').onsubmit=event=>{event.preventDefault();load();};
    let typingTimer=null;
    document.querySelectorAll('#filters input').forEach(input=>input.oninput=()=>{
      if (keepView) {
        keepView=null;
        document.querySelector('#tab-nets')?.classList.remove('active');
        document.querySelector('#tab-scores').classList.add('active');
      }
      clearTimeout(typingTimer); typingTimer=setTimeout(load,300);
    });
    document.querySelector('#show-runs').onchange=()=>{remember(params()); render();};
    // The URL carries the filters for sharing; the browser keeps the last ones
    // so the tab link reopens the page as it was left.
    const FILTERS_KEY='forge-sprt-filters';
    let keepView=null;
    function remember(p) {
      if (keepView) { history.replaceState(null,'',`?${keepView}`); return; }
      history.replaceState(null,'',`?${p}`);
      try { localStorage.setItem(FILTERS_KEY, p.toString()); } catch(error) {}
    }
    function savedFilters() {
      try { return localStorage.getItem(FILTERS_KEY) || ''; } catch(error) { return ''; }
    }
    // The nets view is one fixed test: each net against nn-1a298 at 25k nodes,
    // the same engine on both sides, each net's latest result. Editing a
    // filter leaves it.
    const NETS_VIEW={reference_net:'__FORGE_SPRT_DEFAULT_REFERENCE_NET__', candidate_net:'*', engine:'*',
      reference_engine:'same', tc:'nodes=25000', group_by:'net'};
    const netsView=new URLSearchParams(location.search).get('view')==='nets';
    if (netsView) {
      document.querySelector('#tab-nets')?.classList.add('active');
      document.querySelector('#tab-scores').classList.remove('active');
    }
    const initial=netsView ? new URLSearchParams(NETS_VIEW) : new URLSearchParams(location.search || savedFilters());
    for (const [key,id] of [['reference_net','reference'],['candidate_net','candidate'],['engine','engine'],['reference_engine','reference-engine'],['tc','tc']])
      if(initial.has(key)) document.querySelector(`#${id}`).value=initial.get(key);
    document.querySelector('#show-runs').checked=initial.get('verbose')==='1';
    document.querySelector('#newest').checked=initial.get('group_by')==='net';
    // An old net is still a net to compare with.
    document.querySelector('#old').checked=netsView || initial.get('max_age_days')==='0';
    if (netsView) keepView='view=nets';
    load();
  </script>
</body>
</html>"""

_SPRT_REPORT_HTML = _SPRT_REPORT_HTML.replace(
    "__FORGE_SPRT_DEFAULT_REFERENCE_NET__", SPRT_DEFAULT_REFERENCE_NET,
).replace("__FORGE_SPRT_DEFAULT_ENGINE_FILTER__", SPRT_DEFAULT_ENGINE_FILTER).replace(
    "__FORGE_SPRT_DEFAULT_REFERENCE_ENGINE__", SPRT_DEFAULT_REFERENCE_ENGINE,
).replace("__FORGE_SPRT_DEFAULT_TC__", SPRT_DEFAULT_TC_FILTER)

_SPRT_REPORT_HTML_BYTES = _SPRT_REPORT_HTML.encode()

def _favicon_bytes() -> bytes | None:
    try:
        return _FAVICON_PATH.read_bytes()
    except OSError:
        return None

# One status for all open pages: each refresh is a `forge status` of every
# run on the coordinator, which may be training a net.  An action on the page
# (stop, resume, ...) clears the cache, so it still shows at once.
_STATUS_CACHE_SECONDS = 10.0
# No page has asked for this long: collect anew before answering, or the page
# shows the old state until its next request.
_STATUS_CACHE_MAX_AGE_SECONDS = 20.0
_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_CACHE: dict[str, Any] | None = None
_STATUS_CACHE_EPOCH = 0.0
_STATUS_CACHE_ERROR: str | None = None
_STATUS_REFRESHING = False
_WEB_STATUS_TIMEOUT_SECONDS = 30.0
_WEB_SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=5",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=1",
]
_WEB_HOST = "127.0.0.1"
_WEB_PORT = 0
_WEB_RESTART_DELAY_SECONDS = 0.2
_WEB_RESTARTER_WAIT_SECONDS = 15.0
_WEB_RUN_SNAPSHOT_VERSION = 5
_WEB_STATE_NAME = ".web-state.json"
_WEB_STATE_LOCK = threading.Lock()
_WEB_RESTARTER_CODE = r"""
import json
import os
import subprocess
import sys
import time

payload = json.loads(sys.argv[1])
parent = int(payload["parent"])
deadline = time.time() + float(payload["wait_seconds"])
while time.time() < deadline:
    try:
        os.kill(parent, 0)
    except OSError:
        break
    time.sleep(0.1)
else:
    sys.exit(124)

subprocess.Popen(
    payload["argv"],
    cwd=payload.get("cwd") or None,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
"""

def _collect_status_payload() -> dict[str, Any]:
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs:
        local_payload = _collect_local_status_payload()
        if _status_payload_has_current_run(local_payload):
            _attach_coordinator_web_state(local_payload, coordinator_runs)
            return _merge_lingering_runs(local_payload)
        return _merge_lingering_runs(_collect_coordinator_status_payload(coordinator_runs))
    return _merge_lingering_runs(_collect_local_status_payload())

def _web_state_path() -> Path:
    return runs_dir() / _WEB_STATE_NAME

def _read_web_state() -> dict[str, Any]:
    path = _web_state_path()
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}

def _read_coordinator_web_state(coordinator_runs: str) -> dict[str, Any]:
    try:
        host, runs_path = parse_coordinator(coordinator_runs)
    except ValueError:
        return {}
    state_path = f"{runs_path.rstrip('/')}/{_WEB_STATE_NAME}"
    if host:
        quoted_path = shlex.quote(state_path)
        remote = f"if [ -f {quoted_path} ]; then cat {quoted_path}; else printf '{{}}'; fi"
        result = subprocess.run(
            ["ssh", *_WEB_SSH_OPTS, host, remote],
            capture_output=True,
            text=True,
            check=False,
            timeout=_WEB_STATUS_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            return {}
        raw = result.stdout
    else:
        try:
            raw = Path(state_path).read_text(encoding="utf-8")
        except OSError:
            return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}

def _attach_coordinator_web_state(data: dict[str, Any], coordinator_runs: str) -> None:
    web_state = _read_coordinator_web_state(coordinator_runs)
    data["remote_coordinator"] = coordinator_runs
    remote_lingering_runs = web_state.get("lingering_runs")
    if isinstance(remote_lingering_runs, dict):
        data["remote_lingering_runs"] = remote_lingering_runs
    remote_seen_runs = web_state.get("seen_runs")
    if isinstance(remote_seen_runs, dict):
        data["remote_seen_runs"] = remote_seen_runs
    remote_hidden_runs = web_state.get("hidden_runs")
    if isinstance(remote_hidden_runs, list):
        data["remote_hidden_runs"] = remote_hidden_runs
    remote_deleted_runs = web_state.get("deleted_runs")
    if isinstance(remote_deleted_runs, list):
        data["remote_deleted_runs"] = remote_deleted_runs

def _write_web_state(state: dict[str, Any]) -> None:
    path = _web_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, state)

def _state_dict(state: dict[str, Any], name: str) -> dict[str, Any]:
    value = state.get(name)
    if isinstance(value, dict):
        return value
    value = {}
    state[name] = value
    return value

def _state_list(state: dict[str, Any], name: str) -> list[str]:
    value = state.get(name)
    if not isinstance(value, list):
        value = []
        state[name] = value
    return [str(item) for item in value]

def _path_is_under(path: str, root: str) -> bool:
    try:
        candidate = Path(path).expanduser().resolve(strict=False)
        base = Path(root).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        return False
    return candidate == base or base in candidate.parents

def _payload_belongs_to_web_runs(payload: dict[str, Any], coordinator_runs: str | None) -> bool:
    roots = [str(runs_dir())]
    if coordinator_runs:
        try:
            _host, coordinator_root = parse_coordinator(coordinator_runs)
            roots.append(coordinator_root)
        except ValueError:
            pass
    paths = [str(payload.get(key) or "") for key in ("run_dir", "manifest")]
    paths = [path for path in paths if path]
    if not paths:
        return True
    return any(_path_is_under(path, root) for path in paths for root in roots)

def _payload_belongs_to_coordinator_runs(payload: dict[str, Any], coordinator_runs: str | None) -> bool:
    if not coordinator_runs:
        return False
    try:
        _host, coordinator_root = parse_coordinator(coordinator_runs)
    except ValueError:
        return False
    paths = [str(payload.get(key) or "") for key in ("run_dir", "manifest")]
    return any(path and _path_is_under(path, coordinator_root) for path in paths)

def _seen_run_tracks_completion(info: Any, coordinator_runs: str | None) -> bool:
    if not isinstance(info, dict):
        return coordinator_runs is None
    source = str(info.get("source") or "")
    if source in {"remember", "status"}:
        return True
    return coordinator_runs is None

def _payload_local_manifest_missing(payload: dict[str, Any], coordinator_runs: str | None) -> bool:
    roots = [str(runs_dir())]
    if coordinator_runs:
        try:
            host, coordinator_root = parse_coordinator(coordinator_runs)
            if not host:
                roots.append(coordinator_root)
        except ValueError:
            pass
    manifest = str(payload.get("manifest") or "")
    if not manifest:
        run_dir = str(payload.get("run_dir") or "")
        manifest = str(Path(run_dir) / RUN_MANIFEST_NAME) if run_dir else ""
    if not manifest or not any(_path_is_under(manifest, root) for root in roots):
        return False
    return not Path(manifest).expanduser().is_file()

def remember_web_run(run: str, *, coordinator_runs: str | None = None) -> None:
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        deleted = set(_state_list(state, "deleted_runs"))
        if run in deleted:
            return
        hidden = set(_state_list(state, "hidden_runs"))
        hidden.discard(run)
        _state_dict(state, "seen_runs")[run] = {
            "coordinator": coordinator_runs,
            "last_seen": time.time(),
            "source": "remember",
        }
        state["hidden_runs"] = sorted(hidden)
        state["deleted_runs"] = sorted(deleted)
        _write_web_state(state)
    _invalidate_status_cache()

def remember_web_run_payload(payload: dict[str, Any], *, coordinator_runs: str | None = None) -> None:
    run = str(payload.get("run") or "")
    if not run:
        return
    if not _payload_belongs_to_web_runs(payload, coordinator_runs):
        return
    payload = _normalize_web_run_payload(payload)
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        deleted = set(_state_list(state, "deleted_runs"))
        if run in deleted:
            return
        hidden = set(_state_list(state, "hidden_runs"))
        hidden.discard(run)
        _state_dict(state, "seen_runs")[run] = {
            "coordinator": coordinator_runs,
            "last_seen": time.time(),
            "source": "remember",
        }
        if _run_payload_done(payload):
            _state_dict(state, "lingering_runs")[run] = payload
        state["hidden_runs"] = sorted(hidden)
        state["deleted_runs"] = sorted(deleted)
        _write_web_state(state)
    _invalidate_status_cache()

def _run_payload_state(run: dict[str, Any]) -> str:
    return str(run.get("state") or "")

def _run_payload_done(run: dict[str, Any]) -> bool:
    if _run_payload_state(run) == "done":
        return True
    counts = run.get("counts")
    if not isinstance(counts, dict):
        return False
    try:
        return (
            int(counts.get("done") or 0) == int(run.get("tasks") or 0)
            and int(counts.get("fail") or 0) == 0
            and int(counts.get("running") or 0) == 0
            and int(counts.get("claimed") or 0) == 0
            and int(counts.get("stale") or 0) == 0
            and int(counts.get("pending") or 0) == 0
        )
    except (TypeError, ValueError):
        return False

def _normalize_web_run_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not _run_payload_done(payload):
        return payload
    normalized = copy.deepcopy(payload)
    normalized["state"] = "done"
    if "progress_graph" in normalized:
        normalized["progress_graph"] = _compact_web_graph(
            normalized["progress_graph"],
            _WEB_HISTORY_GRAPH_POINTS,
        )
    normalized["web_snapshot_version"] = _WEB_RUN_SNAPSHOT_VERSION
    return normalized

def _commands_need_refresh(payload: dict[str, Any]) -> bool:
    commands = payload.get("commands")
    if not isinstance(commands, list) or not commands:
        return True
    for item in commands:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "")
        command = str(item.get("command") or "")
        if label.startswith("sprt:") or "--name sprt_" in command or "{output_dir}/sprt_" in command:
            return True
        if re.search(r"(?<!\S)--srand(?:=|\s+)\d+\b", command):
            return True
    return False

def _progress_graph_needs_refresh(payload: dict[str, Any]) -> bool:
    graph = payload.get("progress_graph")
    if not isinstance(graph, dict):
        if _run_payload_done(payload) and str(payload.get("kind") or "").lower() == "selfplay":
            return True
        return False
    if graph.get("version") != PROGRESS_GRAPH_VERSION:
        return True
    raw_series = graph.get("series")
    if not isinstance(raw_series, list):
        return False
    series = {
        str(item.get("name") or "").lower(): item
        for item in raw_series
        if isinstance(item, dict)
    }
    elo = series.get("elo")
    ci = series.get("ci")
    if isinstance(elo, dict) and isinstance(ci, dict):
        for key in ("band_series", "band_scale", "band_max_fraction", "scale"):
            if key not in elo:
                return True
    llr = series.get("llr")
    if isinstance(llr, dict):
        for key in ("min", "max", "scale"):
            if key not in llr:
                return True
    return False

def _web_run_snapshot_needs_refresh(payload: dict[str, Any]) -> bool:
    return (
        payload.get("web_snapshot_version") != _WEB_RUN_SNAPSHOT_VERSION
        or _commands_need_refresh(payload)
        or _progress_graph_needs_refresh(payload)
    )

def _collect_named_run_payload(run: str, coordinator_runs: str | None) -> dict[str, Any] | None:
    result = _run_web_cli(["status", run, "--json"], coordinator_runs=coordinator_runs)
    if result.returncode not in (0, 1) or not result.stdout.strip():
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("counts"), dict):
        return None
    return payload

def _merge_lingering_runs(payload: dict[str, Any]) -> dict[str, Any]:
    runs = payload.get("runs")
    if not isinstance(runs, list):
        return payload
    remote_lingering_runs = payload.pop("remote_lingering_runs", {})
    remote_hidden_runs = payload.pop("remote_hidden_runs", [])
    remote_deleted_runs = payload.pop("remote_deleted_runs", [])
    remote_seen_runs = payload.pop("remote_seen_runs", {})
    remote_coordinator_runs = payload.pop("remote_coordinator", None)
    coordinator_runs = payload.get("coordinator")
    coordinator = str(coordinator_runs) if coordinator_runs else None
    remote_coordinator = str(remote_coordinator_runs) if remote_coordinator_runs else coordinator
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        seen = _state_dict(state, "seen_runs")
        linger = _state_dict(state, "lingering_runs")
        hidden = set(_state_list(state, "hidden_runs"))
        deleted = set(_state_list(state, "deleted_runs"))
        command_checked = set(_state_list(state, "command_checked_runs"))
        refreshed_done = set()
        missing_named_runs = set()
        if isinstance(remote_hidden_runs, list):
            hidden.update(str(item) for item in remote_hidden_runs)
        if isinstance(remote_deleted_runs, list):
            deleted.update(str(item) for item in remote_deleted_runs)
        status_names = {
            str(item.get("run"))
            for item in runs
            if (
                isinstance(item, dict)
                and item.get("run") is not None
                and not _run_payload_done(item)
            )
        }
        deleted.difference_update(status_names)
        hidden.difference_update(deleted)
        runs = [
            item
            for item in runs
            if not (
                isinstance(item, dict)
                and item.get("run") is not None
                and str(item["run"]) in deleted
            )
        ]
        visible_names = {
            str(item.get("run"))
            for item in runs
            if isinstance(item, dict) and item.get("run") is not None
        }

        for item in runs:
            if not isinstance(item, dict) or item.get("run") is None:
                continue
            name = str(item["run"])
            if name in deleted:
                seen.pop(name, None)
                linger.pop(name, None)
                command_checked.discard(name)
                continue
            if _run_payload_done(item):
                if name not in hidden:
                    linger[name] = _normalize_web_run_payload(item)
            else:
                hidden.discard(name)
                command_checked.discard(name)
                seen[name] = {"coordinator": coordinator, "last_seen": time.time(), "source": "status"}
                linger.pop(name, None)

        for name, info in list(seen.items()):
            if name in deleted:
                seen.pop(name, None)
                linger.pop(name, None)
                command_checked.discard(name)
                continue
            if name in visible_names or name in hidden or name in linger:
                continue
            if isinstance(info, dict):
                run_coordinator = info.get("coordinator")
                run_coordinator = str(run_coordinator) if run_coordinator else None
            else:
                run_coordinator = coordinator
            final_payload = _collect_named_run_payload(name, run_coordinator)
            if final_payload is None:
                missing_named_runs.add(name)
                seen.pop(name, None)
                linger.pop(name, None)
                command_checked.discard(name)
                continue
            if _run_payload_done(final_payload):
                linger[name] = _normalize_web_run_payload(final_payload)
                refreshed_done.add(name)
                if not _web_run_snapshot_needs_refresh(final_payload):
                    command_checked.discard(name)
                else:
                    command_checked.add(name)
            elif _run_payload_state(final_payload) not in ("", "empty"):
                runs.append(final_payload)
            else:
                seen.pop(name, None)
                linger.pop(name, None)
                command_checked.discard(name)

        if isinstance(remote_lingering_runs, dict):
            for name, item in remote_lingering_runs.items():
                name = str(name)
                if name in deleted:
                    continue
                if name in hidden or name in visible_names or name in linger or not isinstance(item, dict):
                    continue
                if name in missing_named_runs:
                    continue
                remote_seen = remote_seen_runs.get(name) if isinstance(remote_seen_runs, dict) else None
                if (
                    not _seen_run_tracks_completion(seen.get(name), remote_coordinator)
                    and not _seen_run_tracks_completion(remote_seen, remote_coordinator)
                ):
                    continue
                if not _run_payload_done(item):
                    continue
                if not _payload_belongs_to_web_runs(item, remote_coordinator):
                    continue
                final_payload = _collect_named_run_payload(name, remote_coordinator)
                if (
                    final_payload is None
                    or not _run_payload_done(final_payload)
                    or not _payload_belongs_to_web_runs(final_payload, remote_coordinator)
                ):
                    continue
                linger[name] = _normalize_web_run_payload(final_payload)
                refreshed_done.add(name)
                if not _web_run_snapshot_needs_refresh(final_payload):
                    command_checked.discard(name)
                else:
                    command_checked.add(name)
                seen[name] = {"coordinator": remote_coordinator, "last_seen": time.time(), "source": "status"}

        for name, item in list(linger.items()):
            if name in deleted:
                linger.pop(name, None)
                seen.pop(name, None)
                command_checked.discard(name)
                continue
            item_seen = seen.get(name)
            if isinstance(item_seen, dict):
                item_coordinator_raw = item_seen.get("coordinator")
                item_coordinator = str(item_coordinator_raw) if item_coordinator_raw else coordinator
            else:
                item_coordinator = coordinator
            if name in hidden:
                linger.pop(name, None)
                command_checked.discard(name)
                continue
            if isinstance(item, dict) and not _payload_belongs_to_web_runs(item, item_coordinator):
                linger.pop(name, None)
                seen.pop(name, None)
                command_checked.discard(name)
                continue
            if (
                isinstance(item, dict)
                and _payload_belongs_to_coordinator_runs(item, item_coordinator)
                and not _seen_run_tracks_completion(seen.get(name), item_coordinator)
            ):
                linger.pop(name, None)
                seen.pop(name, None)
                command_checked.discard(name)
                continue
            if isinstance(item, dict) and _payload_local_manifest_missing(item, item_coordinator):
                linger.pop(name, None)
                seen.pop(name, None)
                command_checked.discard(name)
                continue
            if name not in visible_names and isinstance(item, dict):
                if item.get("web_snapshot_version") != _WEB_RUN_SNAPSHOT_VERSION:
                    command_checked.discard(name)
                if not _web_run_snapshot_needs_refresh(item):
                    command_checked.discard(name)
                if (
                    _run_payload_done(item)
                    and _web_run_snapshot_needs_refresh(item)
                    and name not in refreshed_done
                    and name not in command_checked
                ):
                    final_payload = _collect_named_run_payload(name, item_coordinator)
                    command_checked.add(name)
                    if (
                        final_payload is not None
                        and _run_payload_done(final_payload)
                        and _payload_belongs_to_web_runs(final_payload, item_coordinator)
                    ):
                        item = _normalize_web_run_payload(final_payload)
                        linger[name] = item
                        if not _web_run_snapshot_needs_refresh(item):
                            command_checked.discard(name)
                item = _normalize_web_run_payload(item)
                linger[name] = item
                runs.append(item)

        state["hidden_runs"] = sorted(hidden)
        state["deleted_runs"] = sorted(deleted)
        state["command_checked_runs"] = sorted(name for name in command_checked if name in linger and name not in hidden)
        _write_web_state(state)
    payload["runs"] = runs
    return payload

def _status_payload_has_current_run(payload: dict[str, Any]) -> bool:
    for run in payload.get("runs") or []:
        counts = run.get("counts") if isinstance(run, dict) else None
        if not isinstance(counts, dict):
            continue
        if _run_payload_state(run) == "stopped":
            continue
        active = int(counts.get("running") or 0) + int(counts.get("claimed") or 0) + int(counts.get("stale") or 0)
        started = active + int(counts.get("done") or 0) + int(counts.get("fail") or 0)
        if active > 0 or (started > 0 and int(counts.get("pending") or 0) > 0):
            return True
    return False

def _collect_local_status_payload() -> dict[str, Any]:
    env = os.environ.copy()
    env[COORDINATOR_RUNS_ENV] = ""
    result = subprocess.run(
        [sys.executable, str(script_path()), "status", "--json"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=_WEB_STATUS_TIMEOUT_SECONDS,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or f"forge status exit {result.returncode}")
    data = json.loads(result.stdout)
    data["coordinator"] = None
    return data

def _collect_coordinator_status_payload(
    coordinator_runs: str,
    *,
    attach_web_state: bool = True,
) -> dict[str, Any]:
    host, runs_path = parse_coordinator(coordinator_runs)
    command = ["status", "--json"]
    if host:
        remote = (
            "command -v forge >/dev/null 2>&1 || "
            "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
            f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
            f"{shlex.quote(COLOR_ENV)}=never "
            f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
            f"forge {shell_join(command)}"
        )
        result = subprocess.run(
            ["ssh", *_WEB_SSH_OPTS, host, remote],
            capture_output=True,
            text=True,
            check=False,
            timeout=_WEB_STATUS_TIMEOUT_SECONDS,
        )
    else:
        env = os.environ.copy()
        env[COORDINATOR_RUNS_ENV] = ""
        env[COLOR_ENV] = "never"
        env[RUNS_DIR_ENV] = runs_path
        result = subprocess.run(
            [sys.executable, str(script_path()), *command],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=_WEB_STATUS_TIMEOUT_SECONDS,
        )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or f"forge status exit {result.returncode}")
    data = json.loads(result.stdout)
    data["coordinator"] = coordinator_runs
    if attach_web_state:
        _attach_coordinator_web_state(data, coordinator_runs)
    return data


def _coordinator_runs_are_local(coordinator_runs: str) -> bool:
    """On the coordinator itself both are the same runs; asking once is enough."""
    host, runs_path = parse_coordinator(coordinator_runs)
    if host and not coordinator_host_is_local(host):
        return False
    return Path(runs_path).expanduser().resolve() == runs_dir().resolve()


def _collect_live_status_payload() -> dict[str, Any]:
    """Collect only live/queued status; history has its own paginated API."""
    coordinator_runs = configured_coordinator_runs()
    if coordinator_runs and _coordinator_runs_are_local(coordinator_runs):
        data = _collect_local_status_payload()
        data["coordinator"] = coordinator_runs
    elif coordinator_runs:
        local_payload = _collect_local_status_payload()
        if _status_payload_has_current_run(local_payload):
            data = local_payload
        else:
            data = _collect_coordinator_status_payload(coordinator_runs, attach_web_state=False)
    else:
        data = _collect_local_status_payload()
    data["runs"] = [
        run for run in data.get("runs", [])
        if isinstance(run, dict)
        and (
            _run_payload_state(run) in {"current", "stopping", "queued", "stalled", "stopped"}
            or _payload_active_count(run) > 0
        )
    ]
    return data

def _refresh_status_cache() -> None:
    global _STATUS_CACHE, _STATUS_CACHE_EPOCH, _STATUS_CACHE_ERROR, _STATUS_REFRESHING
    try:
        data = _collect_live_status_payload()
        fetched_at = time.time()
        data["timestamp"] = fetched_at
        with _STATUS_CACHE_LOCK:
            _STATUS_CACHE = data
            _STATUS_CACHE_EPOCH = fetched_at
            _STATUS_CACHE_ERROR = None
    except Exception as exc:
        with _STATUS_CACHE_LOCK:
            _STATUS_CACHE_ERROR = str(exc)
    finally:
        with _STATUS_CACHE_LOCK:
            _STATUS_REFRESHING = False

def _start_status_refresh() -> None:
    global _STATUS_REFRESHING
    with _STATUS_CACHE_LOCK:
        if _STATUS_REFRESHING:
            return
        _STATUS_REFRESHING = True
    thread = threading.Thread(target=_refresh_status_cache, daemon=True)
    thread.start()

def _empty_status_payload(*, loading: bool, error: str | None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "runs": [],
        "collapsed_failures": [],
        "collapsed_failures_count": 0,
        "coordinator": configured_coordinator_runs() or None,
        "timestamp": time.time(),
        "loading": loading,
        "refreshing": loading,
    }
    if error:
        data["error"] = error
    return data


_WEB_API_RUN_FIELDS = {
    "commands",
    "correction",
    "limits",
    "comment",
    "completed_at",
    "created_at",
    "display",
    "done",
    "fail",
    "full_eta_s",
    "kind",
    "pending",
    "progress_graph",
    "run",
    "sections",
    "state",
    "tasks",
}

_WEB_GRAPH_POINTS = 256
_WEB_HISTORY_GRAPH_POINTS = 64


def _compact_web_graph(graph: Any, limit: int = _WEB_GRAPH_POINTS) -> Any:
    if not isinstance(graph, dict) or not isinstance(graph.get("series"), list):
        return graph
    compact = dict(graph)
    compact["series"] = []
    for item in graph["series"]:
        series = dict(item) if isinstance(item, dict) else item
        points = series.get("points") if isinstance(series, dict) else None
        if isinstance(points, list) and len(points) > limit:
            last = len(points) - 1
            series["points"] = [points[round(i * last / (limit - 1))] for i in range(limit)]
        compact["series"].append(series)
    return compact


def _compact_web_api_run(run: dict[str, Any]) -> dict[str, Any]:
    try:
        # Snapshots of finished runs show the correction recorded now.
        run = apply_correction(run)
    except Exception:
        pass
    compact = {
        key: value
        for key, value in run.items()
        if key in _WEB_API_RUN_FIELDS
    }
    name = str(run.get("run") or "")
    # Read now, not from the snapshot: a machine can outlive its run a little.
    if (cost := run_cost_texts().get(name)) is not None:
        compact["cloud_cost"], compact["cloud_usd"] = cost, run_cost_usd().get(name)
        ends = run_cloud_until()
        if name in ends:
            compact["cloud_until"] = ends[name] or 0  # 0: with the run
            compact["cloud_usd_hour"] = run_usd_per_hour().get(name)
    if isinstance(compact.get("comment"), str):
        compact["comment"] = with_versions(compact["comment"])
    if "progress_graph" in compact:
        limit = _WEB_GRAPH_POINTS if run.get("state") in {"current", "stopping"} else _WEB_HISTORY_GRAPH_POINTS
        compact["progress_graph"] = _compact_web_graph(compact["progress_graph"], limit)
    sections = run.get("sections")
    if not isinstance(sections, dict):
        return compact
    compact_sections: dict[str, Any] = {}
    for name in ("active", "workers", "unassigned", "pending", "fail"):
        section = sections.get(name)
        if not isinstance(section, dict):
            continue
        if name == "active":
            fields = ("count", "fields", "hosts", "summary", "summary_text", "tasks")
        elif name == "workers":
            fields = ("count", "processes")
        elif name == "unassigned":
            fields = ("count", "workers")
        else:
            fields = ("count", "groups")
        compact_sections[name] = {
            key: section[key]
            for key in fields
            if key in section
        }
        groups = compact_sections[name].get("groups")
        if isinstance(groups, dict):
            compact_sections[name]["groups"] = {
                str(label): {
                    "count": len(values),
                    "ranges": format_status_values(values),
                }
                for label, values in groups.items()
                if isinstance(values, list)
            }
    compact["sections"] = compact_sections
    return compact


def _compact_web_api_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact = dict(payload)
    runs = payload.get("runs")
    if isinstance(runs, list):
        compact["runs"] = [
            _compact_web_api_run(run)
            for run in runs
            if isinstance(run, dict)
        ]
    return compact


def _history_web_state() -> dict[str, Any]:
    coordinator_runs = configured_coordinator_runs()
    return _read_coordinator_web_state(coordinator_runs) if coordinator_runs else _read_web_state()


def _api_history(query: str) -> bytes:
    values = parse_qs(query, keep_blank_values=True)

    def integer(name: str, default: int) -> int:
        raw = values.get(name, [str(default)])[-1]
        return int(raw)

    page = integer("page", 0)
    limit = integer("limit", 10)
    if page < 0:
        raise ValueError("page must be non-negative")
    if limit < 1 or limit > 50:
        raise ValueError("limit must be between 1 and 50")
    state = _history_web_state()
    lingering = state.get("lingering_runs")
    hidden = set(_state_list(state, "hidden_runs"))
    deleted = set(_state_list(state, "deleted_runs"))
    runs = [
        _normalize_web_run_payload(payload)
        for name, payload in (lingering.items() if isinstance(lingering, dict) else [])
        if isinstance(payload, dict) and str(name) not in hidden and str(name) not in deleted
    ]

    def sort_key(run: dict[str, Any]) -> tuple[float, str]:
        # The run that finished last is on top, however long it ran: a long
        # training started days ago must not sink below the runs started after it.
        completed = parse_timestamp_epoch(run.get("completed_at"))
        if completed is not None:
            return (completed, str(run.get("run") or ""))
        created = parse_timestamp_epoch(run.get("created_at"))
        if created is None:
            matches = list(re.finditer(r"(\d{8})-(\d{6})", str(run.get("run") or "")))
            if matches:
                try:
                    created = datetime.datetime.strptime("".join(matches[-1].groups()), "%Y%m%d%H%M%S").timestamp()
                except ValueError:
                    pass
        return (created or 0.0, str(run.get("run") or ""))

    runs.sort(key=sort_key, reverse=True)
    total = len(runs)
    pages = (total + limit - 1) // limit
    if pages and page >= pages:
        page = pages - 1
    start = page * limit
    payload = {
        "runs": [_compact_web_api_run(run) for run in runs[start:start + limit]],
        "page": page,
        "pages": pages,
        "limit": limit,
        "total": total,
    }
    return json.dumps(payload, separators=(",", ":")).encode()


_COST_CHECK_SECONDS = 120
_COST_CHECKED = 0.0


def _start_bill_refresh() -> None:
    global _COST_CHECKED

    def refresh() -> None:
        with _BILL_LOCK:
            for pool in cloud_pools().values():
                try:
                    settle_costs(pool)  # AWS takes spot machines back without telling
                    refresh_bill(pool)
                except Exception as exc:
                    print(f"aws bill: {exc}", file=sys.stderr)

    now = time.time()
    check = now - _COST_CHECKED >= _COST_CHECK_SECONDS and any(item["live"] for item in cost_records())
    if not _BILL_LOCK.locked() and (check or now - float(read_bill().get("asked_epoch") or 0) >= BILL_SECONDS):
        _COST_CHECKED = now
        threading.Thread(target=refresh, daemon=True).start()


_BILL_LOCK = threading.Lock()


def _api_status() -> bytes:
    global _STATUS_CACHE, _STATUS_CACHE_EPOCH, _STATUS_CACHE_ERROR
    now = time.time()
    with _STATUS_CACHE_LOCK:
        cached = copy.deepcopy(_STATUS_CACHE)
        cache_epoch = _STATUS_CACHE_EPOCH
        error = _STATUS_CACHE_ERROR
        refreshing = _STATUS_REFRESHING
    if cached is None or now - cache_epoch >= _STATUS_CACHE_MAX_AGE_SECONDS:
        try:
            cached = _collect_live_status_payload()
            cached["timestamp"] = now
            with _STATUS_CACHE_LOCK:
                _STATUS_CACHE = copy.deepcopy(cached)
                _STATUS_CACHE_EPOCH = now
                _STATUS_CACHE_ERROR = None
            cache_epoch = now  # just made: no second refresh right after it
            error = None
        except Exception as exc:
            error = str(exc)
    if not refreshing and (cached is None or now - cache_epoch >= _STATUS_CACHE_SECONDS):
        _start_status_refresh()
        refreshing = True
    if cached is None:
        return json.dumps(_empty_status_payload(loading=True, error=error)).encode()
    cached["refreshing"] = refreshing
    cached["page_version"] = _PAGE_VERSION
    _start_bill_refresh()
    cached["recent_cost"] = recent_cost()
    cached["aws_usd_hour"] = usual_usd_per_hour()
    if error:
        cached["error"] = error
    return json.dumps(_compact_web_api_payload(cached), separators=(",", ":")).encode()


def _api_sprt_score(query: str) -> bytes:
    values = parse_qs(query, keep_blank_values=True)

    def value(name: str, default: str) -> str:
        items = values.get(name)
        return str(items[-1]) if items else default

    payload = sprt_score_report(
        reference_net=value("reference_net", SPRT_DEFAULT_REFERENCE_NET),
        candidate_net=value("candidate_net", "*"),
        engine=value("engine", SPRT_DEFAULT_ENGINE_FILTER),
        reference_engine=value("reference_engine", SPRT_DEFAULT_REFERENCE_ENGINE),
        tc=value("tc", SPRT_DEFAULT_TC_FILTER),
        group_by=value("group_by", "candidate"),
        min_games=int(value("min_games", "1500")),
        max_age_days=int(value("max_age_days", "0")),
        limit=int(value("limit", "20")),
    )
    return json.dumps(payload, separators=(",", ":")).encode()

def _invalidate_status_cache() -> None:
    global _STATUS_CACHE, _STATUS_CACHE_EPOCH, _STATUS_CACHE_ERROR
    with _STATUS_CACHE_LOCK:
        _STATUS_CACHE = None
        _STATUS_CACHE_EPOCH = 0.0
        _STATUS_CACHE_ERROR = None

def _forget_web_run(run: str) -> None:
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        _state_dict(state, "seen_runs").pop(run, None)
        _state_dict(state, "lingering_runs").pop(run, None)
        hidden = [name for name in _state_list(state, "hidden_runs") if name != run]
        deleted = [name for name in _state_list(state, "deleted_runs") if name != run]
        command_checked = [name for name in _state_list(state, "command_checked_runs") if name != run]
        state["hidden_runs"] = hidden
        state["deleted_runs"] = deleted
        state["command_checked_runs"] = command_checked
        _write_web_state(state)
    _invalidate_status_cache()

def _delete_web_run(run: str) -> None:
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        _state_dict(state, "seen_runs").pop(run, None)
        _state_dict(state, "lingering_runs").pop(run, None)
        hidden = [name for name in _state_list(state, "hidden_runs") if name != run]
        deleted = set(_state_list(state, "deleted_runs"))
        deleted.add(run)
        command_checked = [name for name in _state_list(state, "command_checked_runs") if name != run]
        state["hidden_runs"] = hidden
        state["deleted_runs"] = sorted(deleted)
        state["command_checked_runs"] = command_checked
        _write_web_state(state)
    _invalidate_status_cache()

def _hide_web_run(run: str) -> None:
    with _WEB_STATE_LOCK:
        state = _read_web_state()
        hidden = set(_state_list(state, "hidden_runs"))
        hidden.add(run)
        state["hidden_runs"] = sorted(hidden)
        _state_dict(state, "lingering_runs").pop(run, None)
        _write_web_state(state)
    _invalidate_status_cache()

def _payload_run(payload: dict[str, Any], run: str) -> dict[str, Any] | None:
    for item in payload.get("runs") or []:
        if isinstance(item, dict) and str(item.get("run")) == run:
            return item
    return None

def _payload_active_count(run: dict[str, Any]) -> int:
    counts = run.get("counts")
    if isinstance(counts, dict):
        return int(counts.get("running") or 0) + int(counts.get("claimed") or 0) + int(counts.get("stale") or 0)
    sections = run.get("sections")
    active = sections.get("active") if isinstance(sections, dict) else None
    if isinstance(active, dict):
        return int(active.get("count") or 0)
    return int(run.get("running") or 0) + int(run.get("claimed") or 0) + int(run.get("stale") or 0)

def _payload_fail_count(run: dict[str, Any]) -> int:
    sections = run.get("sections")
    fail = sections.get("fail") if isinstance(sections, dict) else None
    if isinstance(fail, dict):
        return int(fail.get("count") or 0)
    counts = run.get("counts")
    if isinstance(counts, dict):
        return int(counts.get("fail") or 0)
    return int(run.get("fail") or 0)

def _validate_web_delete(run: str) -> str | None:
    payload = _collect_status_payload()
    item = _payload_run(payload, run)
    if item is None:
        raise RuntimeError(f"{run}: run is not visible in status")
    if _payload_active_count(item) > 0:
        raise RuntimeError(f"{run}: run has active tasks; stop it before deleting")
    state = _run_payload_state(item)
    if _payload_fail_count(item) <= 0 and not _run_payload_done(item) and state not in {"failed", "stopped"}:
        raise RuntimeError(f"{run}: delete is only available for inactive runs")
    coordinator = payload.get("coordinator")
    return str(coordinator) if coordinator else None

def _run_web_cli(command: list[str], *, coordinator_runs: str | None = None) -> subprocess.CompletedProcess[str]:
    if coordinator_runs:
        host, runs_path = parse_coordinator(coordinator_runs)
        if host:
            remote = (
                "command -v forge >/dev/null 2>&1 || "
                "{ echo 'forge not found in PATH on coordinator' >&2; exit 127; }; "
                f"exec env {shlex.quote(COORDINATOR_RUNS_ENV)}= "
                f"{shlex.quote(COLOR_ENV)}=never "
                f"{shlex.quote(RUNS_DIR_ENV)}={shlex.quote(runs_path)} "
                f"forge {shell_join(command)}"
            )
            return subprocess.run(
                ["ssh", *_WEB_SSH_OPTS, host, remote],
                capture_output=True,
                text=True,
                check=False,
            )
        env = os.environ.copy()
        env[COORDINATOR_RUNS_ENV] = ""
        env[COLOR_ENV] = "never"
        env[RUNS_DIR_ENV] = runs_path
        return subprocess.run(
            [sys.executable, str(script_path()), *command],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
    return subprocess.run(
        [sys.executable, str(script_path()), *command],
        capture_output=True,
        text=True,
        check=False,
    )

def _web_restart_argv() -> list[str]:
    return [
        sys.executable,
        str(script_path()),
        "web",
        "--host",
        _WEB_HOST,
        "--port",
        str(_WEB_PORT),
        "--foreground",
    ]

def _web_restarter_command() -> list[str]:
    payload = {
        "parent": os.getpid(),
        "argv": _web_restart_argv(),
        "cwd": str(Path.cwd()),
        "wait_seconds": _WEB_RESTARTER_WAIT_SECONDS,
    }
    return [sys.executable, "-c", _WEB_RESTARTER_CODE, json.dumps(payload)]

def _start_web_restarter() -> subprocess.Popen[Any]:
    return subprocess.Popen(
        _web_restarter_command(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )

def _shutdown_web_after_response(server: ThreadingHTTPServer) -> None:
    time.sleep(_WEB_RESTART_DELAY_SECONDS)
    server.shutdown()
    server.server_close()

def _schedule_web_restart(server: ThreadingHTTPServer) -> None:
    _start_web_restarter()
    thread = threading.Thread(target=_shutdown_web_after_response, args=(server,), daemon=True)
    thread.start()

_AWS_CHOICES = {
    **{str(minutes): ["aws:max", "--for", f"{minutes}m"] for minutes in range(10, 61, 10)},
    "done": ["aws:max"],
    "stop": ["aws:0"],
}


def _run_aws_command(run: str, value: str) -> subprocess.CompletedProcess[str]:
    if value not in _AWS_CHOICES:
        raise ValueError(f"aws: unknown choice: {value}")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", run):
        raise ValueError("aws: a run is needed")  # without one the command picks a run itself
    entry, *options = _AWS_CHOICES[value]
    result = _run_web_cli(["worker", "set", entry, run, *options])
    if result.returncode == 0:
        _invalidate_status_cache()
    return result


def _run_api_command(run: str, cmd: str, *, server: ThreadingHTTPServer | None = None) -> subprocess.CompletedProcess[str]:
    if cmd == "restart-web":
        if server is None:
            raise ValueError("restart-web requires a server")
        _schedule_web_restart(server)
        return subprocess.CompletedProcess(["restart-web"], 0, stdout="web restart requested\n", stderr="")
    if cmd == "del":
        coordinator_runs = _validate_web_delete(run)
        _delete_web_run(run)
        result = _run_web_cli(["del", run, "--force"], coordinator_runs=coordinator_runs)
        if result.returncode != 0:
            _forget_web_run(run)
        return result
    if cmd == "hide":
        _hide_web_run(run)
        return subprocess.CompletedProcess(["hide", run], 0, stdout="run hidden\n", stderr="")
    if cmd == "stop":
        result = _run_web_cli(["stop", run, "--no-wait"])
        if result.returncode == 0:
            _invalidate_status_cache()
        return result
    if cmd == "resume":
        return _run_web_cli([cmd, run])
    raise ValueError(f"unknown command: {cmd}")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass

    def do_POST(self) -> None:
        if self.path == "/api/cmd":
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                cmd = str(req["cmd"])
                run = str(req.get("run", ""))
                if cmd == "aws":
                    # It costs money: another site's page can post here, but not as JSON.
                    if self.headers.get_content_type() != "application/json":
                        raise ValueError("aws: JSON only")
                    result = _run_aws_command(run, str(req.get("value", "")))
                else:
                    result = _run_api_command(run, cmd, server=self.server)
                body = json.dumps({
                    "ok": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }).encode()
                self._respond(200, "application/json", body)
            except Exception as exc:
                body = json.dumps({"ok": False, "error": str(exc)}).encode()
                self._respond(400, "application/json", body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self) -> None:
        request = urlsplit(self.path)
        path = request.path
        if path in ("/", "/index.html"):
            self._respond(200, "text/html; charset=utf-8", _HTML_BYTES)
        elif path in ("/reports/sprt", "/reports/sprt/"):
            self._respond(200, "text/html; charset=utf-8", _SPRT_REPORT_HTML_BYTES)
        elif path == "/favicon.png":
            body = _favicon_bytes()
            if body is None:
                self.send_response(404)
                self.end_headers()
            else:
                self._respond(200, "image/png", body)
        elif path == "/api/status":
            try:
                body = _api_status()
                self._respond(200, "application/json", body)
            except Exception as exc:
                body = json.dumps({"error": str(exc)}).encode()
                self._respond(500, "application/json", body)
        elif path == "/api/history":
            try:
                self._respond(200, "application/json", _api_history(request.query))
            except ValueError as exc:
                body = json.dumps({"error": str(exc)}).encode()
                self._respond(400, "application/json", body)
        elif path == "/api/reports/sprt/score":
            try:
                self._respond(200, "application/json", _api_sprt_score(request.query))
            except (ValueError, FileNotFoundError) as exc:
                body = json.dumps({"error": str(exc)}).encode()
                self._respond(400, "application/json", body)
        else:
            self.send_response(404)
            self.end_headers()

    def _respond(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def _daemonize() -> None:
    if os.fork():
        sys.exit(0)
    os.setsid()
    if os.fork():
        sys.exit(0)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    os.close(devnull)


def cmd_web(args: argparse.Namespace) -> int:
    global _WEB_HOST, _WEB_PORT
    host = str(args.host)
    port = int(args.port)
    _WEB_HOST = host
    _WEB_PORT = port
    url = f"http://{host}:{port}"
    try:
        server = ThreadingHTTPServer((host, port), _Handler)
    except OSError as exc:
        if exc.errno == 98 or exc.errno == 48:  # EADDRINUSE
            raise SystemExit(f"port {port} already in use — is forge web already running?")
        raise

    def recover_local_queue() -> None:
        if configured_coordinator_runs():
            return
        from .workers import recover_queue_monitors

        recovered = recover_queue_monitors()
        if recovered:
            names = ", ".join(recovered)
            print(f"forge web: recovered queue monitors for {names}", flush=True)

    if getattr(args, "foreground", False):
        recover_local_queue()
        print(f"forge web: {url}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    else:
        print(f"forge web: {url}", flush=True)
        _daemonize()
        recover_local_queue()
        server.serve_forever()
    return 0
