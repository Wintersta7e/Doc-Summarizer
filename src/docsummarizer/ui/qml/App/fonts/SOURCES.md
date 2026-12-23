# Bundled UI fonts

All four families are licensed under the SIL Open Font License 1.1
(https://openfontlicense.org), which permits bundling and redistribution. Each file's name
table carries its copyright and licence notices; `OFL.txt` holds the four copyright lines and
the licence text, which the build copies into `THIRD_PARTY_NOTICES.txt`. Fetched from the
Google Fonts project (https://github.com/google/fonts/tree/main/ofl):

| Family | Files | Source |
|--------|-------|--------|
| Cormorant Garamond | `CormorantGaramond-Regular/SemiBold/Bold.ttf`, `CormorantGaramond-Italic/BoldItalic.ttf` | `ofl/cormorantgaramond/`, instances of the variable fonts |
| Chakra Petch | `ChakraPetch-Regular/Medium/SemiBold.ttf` | `ofl/chakrapetch/`, as published |
| Share Tech Mono | `ShareTechMono-Regular.ttf` | `ofl/sharetechmono/`, as published |
| Saira | `Saira-Regular/Medium/Bold.ttf` | `ofl/saira/`, instances of the variable font |

Qt on Linux draws a variable font at its default weight only (Thin for Saira, Light for
Cormorant Garamond), whatever weight is asked for, so every weight on screen is a file of its
own. Bold is there for the Markdown in a summary. Neither family reserves its font name, so the
instances keep it.

The variable fonts they were made from:

| File | Version | SHA-256 |
|------|---------|---------|
| `Saira[wdth,wght].ttf` | 1.101 | `9d050fc5a01c85f74c4257c207d50b55d1e40c37308c642f974a2c5003231dde` |
| `CormorantGaramond[wght].ttf` | 4.001 | `b20b7d9626dd956b2c5e558692ad328b1f19e3275e2782db4fa07670d83f35e0` |
| `CormorantGaramond-Italic[wght].ttf` | 4.001 | `0f48ea6abb2084537854f7174c470991a463b13036309e3b50a81511611c530d` |

Each instance comes from fontTools 4.69.1, and a second run gives the same bytes:

```bash
fonttools varLib.instancer --static --update-name-table --no-recalc-timestamp \
  "Saira[wdth,wght].ttf" wght=400 -o Saira-Regular.ttf
```

With `wght=500` for Medium, `600` for SemiBold and `700` for Bold; the italics are the `400` and
`700` of the italic font.

Registered at startup by `docsummarizer/ui/fonts.py` so QML resolves them by
family name; bundled into the portable build by `DocSummarizer.spec`.
