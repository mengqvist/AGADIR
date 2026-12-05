Verified additions — 2026-12-05 (N350)

Added 24 papers cited by data/peptides to [references.bib](../../references.bib). Each record is built from its DOI-specific Crossref record and checked against the paper's own first page (every author surname and the title). Prior entries and keys are untouched. The pre-update bibliography is `references.before.bib`; per-record checks are in `reviewed.json`; the full check of every record the data cite is `reasoning/evidence/n350_citations_check.tsv`.

| Citation key | DOI |
| --- | --- |
| Beleid2008 | [10.1111/j.1747-0285.2008.00715.x](https://doi.org/10.1111/j.1747-0285.2008.00715.x) |
| Davis2008 | [10.1002/bip.20996](https://doi.org/10.1002/bip.20996) |
| Dean2011 | [10.3389/fmicb.2011.00128](https://doi.org/10.3389/fmicb.2011.00128) |
| Fort2009 | [10.1002/bip.21166](https://doi.org/10.1002/bip.21166) |
| Graf2007 | [10.1021/ja0660406](https://doi.org/10.1021/ja0660406) |
| Hagarman2010 | [10.1021/ja9058052](https://doi.org/10.1021/ja9058052) |
| HurtadoGomez2007 | [10.2174/092986607780090784](https://doi.org/10.2174/092986607780090784) |
| Kalita2009 | [10.1007/s11259-008-9081-7](https://doi.org/10.1007/s11259-008-9081-7) |
| Kawaguchi2010 | [10.1016/j.bbrc.2010.07.028](https://doi.org/10.1016/j.bbrc.2010.07.028) |
| Kjaergaard2010 | [10.1002/pro.435](https://doi.org/10.1002/pro.435) |
| Lawrence2011 | [10.1016/j.bbrc.2011.05.160](https://doi.org/10.1016/j.bbrc.2011.05.160) |
| Lee2011 | [10.1016/j.regpep.2010.08.010](https://doi.org/10.1016/j.regpep.2010.08.010) |
| Makowska2008 | [10.1002/bip.21077](https://doi.org/10.1002/bip.21077) |
| Monincova2010 | [10.1007/s00726-010-0519-1](https://doi.org/10.1007/s00726-010-0519-1) |
| Mukherjee2008 | [10.1021/jp801721p](https://doi.org/10.1021/jp801721p) |
| Rai2007 | [10.1111/j.1747-0285.2007.00595.x](https://doi.org/10.1111/j.1747-0285.2007.00595.x) |
| Reingewertz2009 | [10.1093/protein/gzp004](https://doi.org/10.1093/protein/gzp004) |
| SchweitzerStenner2007 | [10.1021/bi062224l](https://doi.org/10.1021/bi062224l) |
| Tanaka2009 | [10.1002/psc.1092](https://doi.org/10.1002/psc.1092) |
| Thennarasu2010 | [10.1021/bi101394r](https://doi.org/10.1021/bi101394r) |
| Umezaki2008 | [10.1002/prot.21742](https://doi.org/10.1002/prot.21742) |
| Verbaro2010 | [10.1021/jp109404r](https://doi.org/10.1021/jp109404r) |
| Xiong2010 | [10.1021/bi100176a](https://doi.org/10.1021/bi100176a) |
| Yoon2009 | [10.1002/pro.34](https://doi.org/10.1002/pro.34) |


## N450 DOI-step validation

Completed 47 new manifest entries covering 24 papers. Every DOI was found in
`reports/missing_helicity_papers.tsv`, then fetched afresh from Crossref on
2026-12-05. Replaced `source_pdf` with `doi` and rebuilt all 47 citations from the
bibliography (42 strings changed; five were already identical). Added 24 bibliography
records, bringing the bibliography to 443 records.

All 115 authors were independently transcribed from the papers’ first-page bylines
and checked in both directions against Crossref and the bibliography, including
order, initials, surname particles and suffixes. No missing or extra authors remain
after the documented registry corrections.

- Restored José L. Neira’s missing middle initial and the printed accents in
  Estefanía Hurtado-Gómez and José. The saved page render supports these corrections.
- Preserved Ronald B. Davis Jr.’s suffix and normalized typographic hyphens in names
  so Ann-Beth, Shin-ichi, Mi-Kyung and Byong-Seok retain both initials.
- Supplied Dean’s article number 128 from the PDF footer; Crossref has neither a
  page field nor an article-number field for this record.
- Used print years for Tanaka (2009), Umezaki (2008), Kalita (2009), and Hagarman
  (2010), whose filenames use the preceding online-publication year.
- Removed the article category “Research Letter” from Rai’s title, and cleaned
  the literal escaped thin-space sequence in Graf’s title.

Evidence is in [doi_step_2026-12-05_n450](../../../reasoning/evidence/doi_step_2026-12-05_n450/):
[DOI-list lookup](../../../reasoning/evidence/doi_step_2026-12-05_n450/doi_list_lookup.tsv),
[key-to-PDF map](../../../reasoning/evidence/doi_step_2026-12-05_n450/key_to_pdf.tsv),
[identity checks](../../../reasoning/evidence/doi_step_2026-12-05_n450/identity_check.tsv),
[complete author checks](../../../reasoning/evidence/doi_step_2026-12-05_n450/authors_bidirectional_check.tsv),
and [final validation](../../../reasoning/evidence/doi_step_2026-12-05_n450/final_validation.json).
Raw fresh Crossref responses, fetch timestamps, first-page text, selected page renders,
pre-update snapshots, and executable validation scripts are saved alongside them.

The shared complete map remains `reasoning/evidence/n350_doi_check.tsv` (453 entries).
All 453 manifest DOI checks and 286 cited-record checks pass. Citation regeneration
is a no-op. All older manifest entries, measurement metadata, and validation data
are unchanged; the old bibliography is preserved verbatim before the appended records.
