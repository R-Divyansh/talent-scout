# Agent graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_clarity(assess_clarity)
	clarify(clarify)
	plan_search(plan_search)
	fetch_postings(fetch_postings)
	check_enough(check_enough)
	broaden_search(broaden_search)
	prepare_batches(prepare_batches)
	analyse_batch(analyse_batch)
	compute_stats(compute_stats)
	write_brief(write_brief)
	render(render)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> compute_stats;
	assess_clarity -.-> clarify;
	assess_clarity -.-> plan_search;
	broaden_search --> fetch_postings;
	check_enough -.-> broaden_search;
	check_enough -.-> prepare_batches;
	clarify --> assess_clarity;
	compute_stats --> write_brief;
	fetch_postings --> check_enough;
	intake --> assess_clarity;
	plan_search --> fetch_postings;
	prepare_batches -.-> analyse_batch;
	prepare_batches -.-> compute_stats;
	write_brief --> render;
	render --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
