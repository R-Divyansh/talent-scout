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
	analyse(analyse)
	write_brief(write_brief)
	render(render)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse --> write_brief;
	assess_clarity -.-> clarify;
	assess_clarity -.-> plan_search;
	broaden_search --> fetch_postings;
	check_enough -.-> analyse;
	check_enough -.-> broaden_search;
	clarify --> assess_clarity;
	fetch_postings --> check_enough;
	intake --> assess_clarity;
	plan_search --> fetch_postings;
	write_brief --> render;
	render --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
