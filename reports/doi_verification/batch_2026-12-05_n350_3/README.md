Verified additions — 2026-12-05 (N350)

Added 25 papers cited by data/peptides to [references.bib](../../references.bib). Each record is built from its DOI-specific Crossref record and checked against the paper's own first page (every author surname and the title). Prior entries and keys are untouched. The pre-update bibliography is `references.before.bib`; per-record checks are in `reviewed.json`; the full check of every record the data cite is `reasoning/evidence/n350_citations_check.tsv`.

| Citation key | DOI |
| --- | --- |
| Arai2015 | [10.1073/pnas.1512799112](https://doi.org/10.1073/pnas.1512799112) |
| Crevenna2012 | [10.1016/j.bpj.2012.01.035](https://doi.org/10.1016/j.bpj.2012.01.035) |
| Ebbinghaus2012 | [10.1016/j.bpj.2012.06.013](https://doi.org/10.1016/j.bpj.2012.06.013) |
| Elbaum2014 | [10.1021/bi500117c](https://doi.org/10.1021/bi500117c) |
| Haerteis2012 | [10.1159/000312590](https://doi.org/10.1159/000312590) |
| Harada2016 | [10.1002/1873-3468.12482](https://doi.org/10.1002/1873-3468.12482) |
| Huang2012 | [10.3390/ijms13066849](https://doi.org/10.3390/ijms13066849) |
| Huang2014 | [10.1007/s13238-014-0061-0](https://doi.org/10.1007/s13238-014-0061-0) |
| Iesmantavicius2013 | [10.1021/ja4045532](https://doi.org/10.1021/ja4045532) |
| Iesmantavicius2014 | [10.1002/anie.201307712](https://doi.org/10.1002/anie.201307712) |
| Liang2016 | [10.1371/journal.pone.0154327](https://doi.org/10.1371/journal.pone.0154327) |
| Makowska2012 | [10.1002/bip.22013](https://doi.org/10.1002/bip.22013) |
| Mercurio2016 | [10.1002/cbic.201600413](https://doi.org/10.1002/cbic.201600413) |
| Migliolo2016 | [10.1016/j.bbamem.2016.04.003](https://doi.org/10.1016/j.bbamem.2016.04.003) |
| Polzien2011 | [10.1016/j.bbagen.2010.11.002](https://doi.org/10.1016/j.bbagen.2010.11.002) |
| Rangel2011 | [10.1016/j.toxicon.2011.04.014](https://doi.org/10.1016/j.toxicon.2011.04.014) |
| Rovo2014 | [10.1021/bi500033c](https://doi.org/10.1021/bi500033c) |
| Saenz2014 | [10.1016/j.molimm.2013.09.007](https://doi.org/10.1016/j.molimm.2013.09.007) |
| Samejima2015 | [10.1074/jbc.m115.645317](https://doi.org/10.1074/jbc.m115.645317) |
| Tinoco2014 | [10.1016/j.bbapap.2014.02.016](https://doi.org/10.1016/j.bbapap.2014.02.016) |
| Ulaeto2016 | [10.1128/aac.02146-15](https://doi.org/10.1128/aac.02146-15) |
| Ulrich2016 | [10.1016/j.str.2016.09.007](https://doi.org/10.1016/j.str.2016.09.007) |
| Vermeer2012 | [10.1074/jbc.m112.359067](https://doi.org/10.1074/jbc.m112.359067) |
| Walavalkar2013 | [10.1074/jbc.m112.431346](https://doi.org/10.1074/jbc.m112.431346) |
| ZamoraCarreras2015 | [10.1002/chem.201500447](https://doi.org/10.1002/chem.201500447) |

## Complete DOI audit

This batch updates 51 manifest entries for 25 papers. All 25 DOI-specific Crossref
records were fetched on 2026-12-05. The bibliography contains 185 published authors;
all were checked in both directions against Crossref and independently read bylines.

Migliolo 2016 is a documented version difference: the downloaded accepted manuscript
has 14 authors, while the [published first page](https://www.sciencedirect.com/science/article/pii/S0005273616301298/pdf#page=1)
and Crossref have 15, adding Jordi Vila Estape after Ignasi Roca-Subira. The bibliography
uses the complete published byline; the PDF map retains the extraction source.
Seven early-view papers now use final publication coordinates. Haerteis's title uses
the Greek alpha printed on the paper; the registry has Latin a.

Committed evidence:

- `key_to_pdf.tsv`: all 51 new manifest keys, DOIs, bibliography keys and original PDF paths.
- `doi_list_lookup.tsv`: the existing list used to identify each DOI.
- `crossref_fetches.json` and `crossref_records/`: fresh registry responses and fetch timestamps.
- `identity_check.tsv`: citation, filename and PDF comparisons, version notes and source hashes.
- `first_page_review.json`: independently transcribed complete bylines and publication fields.
- `authors_bidirectional_check.tsv`: author comparison results, including the version difference.
- `final_validation.json`: 504 manifest DOI checks pass; 311 used bibliography records pass;
  citation rebuild proposes zero changes; earlier entries and measurement metadata are unchanged.

The larger working audit, page renders and validation scripts remain locally in
`reasoning/evidence/doi_step_2026-12-05_n460/`. Source PDFs remain local under `doc/`.
