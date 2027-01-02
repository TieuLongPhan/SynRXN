window.SYNRXN_CATALOG = {
  "schema_version": "1.0",
  "release": {
    "version": "1.6.0",
    "doi": null,
    "partition": "main",
    "release_status": "candidate",
    "generated_at": "2026-10-15T18:48:20Z",
    "dataset_count": 47,
    "integrity": "verified"
  },
  "datasets": [
    {
      "id": "aam/brenda",
      "task": "aam",
      "name": "brenda",
      "title": "BRENDA balanced atom mappings",
      "description": "IUBMB-marked, structure-complete, atom- and charge-balanced BRENDA reactions mapped with SynKit.",
      "benchmark_role": "Evaluate mapping methods on a conservative biochemical reaction subset with computational mapping quality control.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "hauenstein2026brenda"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 3138,
      "size": 385458,
      "sha256": "dad050fba14ab6160480e6802cf81fc82ea3a70e1ccb1af9d251796cd7374580",
      "columns": [
        "r_id",
        "ground_truth",
        "rxn",
        "original_id",
        "pubmed_ids"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "pubmed_ids": {
          "role": "provenance",
          "description": "JSON array of PubMed identifiers linked by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "ground_truth": "[CH2:1]=[CH:2][CH2:3][C:4](=[O:5])[S:6][CH2:7][CH2:8][N:9]=[C:10]([OH:11])[CH2:12][CH2:13][N:14]=[C:15]([OH:16])[C@H:17]([OH:18])[C:19]([CH3:20])([CH3:21])[CH2:22][O:23][P:24](=[O:25])([OH:26])[O:27][P:28](=[O:29])([OH:30])[O:31][CH2:32][C@H:33]1[O:34][C@@H:35]([n:36]2[cH:37][n:38][c:39]3[c:40]([NH2:41])[n:42][cH:43][…",
          "rxn": "C=CCC(=O)SCCN=C(O)CCN=C(O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O\u003e\u003eC/C=C/C(=O)SCCN=C(O)CCN=C(O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O",
          "original_id": "I/1",
          "pubmed_ids": "[\"9349\"]"
        },
        {
          "r_id": "1",
          "ground_truth": "[CH3:1][C:2]([CH3:3])([CH2:4][OH:5])[C@@H:6]([OH:7])[C:8](=[O:9])[OH:10].[NH2:11][CH2:12][CH2:13][C:14](=[O:15])[OH:16].[NH2:17][c:18]1[n:19][cH:20][n:21][c:22]2[c:23]1[n:24][cH:25][n:26]2[C@@H:27]1[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([OH:34])[O:35][P:36](=[O:37])([OH:38])[O:39][P:40](=[O:41])([OH:42])[OH:43])…",
          "rxn": "CC(C)(CO)[C@@H](O)C(=O)O.NCCC(=O)O.Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O\u003e\u003eCC(C)(CO)[C@@H](O)C(O)=NCCC(=O)O.Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O.O=P(O)(O)OP(=O)(O)O",
          "original_id": "I/101",
          "pubmed_ids": "[\"29343701\",\"357689\"]"
        },
        {
          "r_id": "2",
          "ground_truth": "[CH3:1][C:2]([OH:3])=[N:4][C@H:5]1[C@@H:6]([O:7][P:8](=[O:9])([OH:10])[O:11][P:12](=[O:13])([OH:14])[O:15][CH2:16][C@H:17]2[O:18][C@@H:19]([n:20]3[cH:21][cH:22][c:23]([OH:24])[n:25][c:26]3=[O:27])[C@H:28]([OH:29])[C@@H:30]2[OH:31])[O:32][C@H:33]([CH2:34][OH:35])[C@@H:36]([OH:37])[C@@H:38]1[O:39][C@H:40]([CH3:41])[C:42…",
          "rxn": "CC(O)=N[C@H]1[C@@H](OP(=O)(O)OP(=O)(O)OC[C@H]2O[C@@H](n3ccc(O)nc3=O)[C@H](O)[C@@H]2O)O[C@H](CO)[C@@H](O)[C@@H]1O[C@H](C)C(O)=N[C@@H](C)C(O)=N[C@H](CCC(O)=N[C@@H](CCCCN)C(=O)O)C(=O)O.C[C@@H](N)C(O)=N[C@H](C)C(=O)O.Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O\u003e\u003eCC(O)=N[C@H]1[C@@H](OP(=O)(O)O…",
          "original_id": "I/102",
          "pubmed_ids": "[\"9166795\"]"
        },
        {
          "r_id": "3",
          "ground_truth": "[NH2:1][CH2:2][CH2:3][C:4](=[O:5])[OH:6].[NH2:7][C@@H:8]([CH2:9][c:10]1[cH:11][n:12][cH:13][nH:14]1)[C:15](=[O:16])[OH:17].[NH2:18][c:19]1[n:20][cH:21][n:22][c:23]2[c:24]1[n:25][cH:26][n:27]2[C@@H:28]1[O:29][C@H:30]([CH2:31][O:32][P:33](=[O:34])([OH:35])[O:36][P:37](=[O:38])([OH:39])[O:40][P:41](=[O:42])([OH:43])[OH:4…",
          "rxn": "NCCC(=O)O.N[C@@H](Cc1cnc[nH]1)C(=O)O.Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O\u003e\u003eNCCC(O)=N[C@@H](Cc1cnc[nH]1)C(=O)O.Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O.O=P(O)(O)O",
          "original_id": "I/103",
          "pubmed_ids": "[\"14404206\",\"6052438\"]"
        },
        {
          "r_id": "4",
          "ground_truth": "[O:1]=[C:2]1[O:3][C@H:4]([CH2:5][OH:6])[C@@H:7]([OH:8])[C@@H:9]1[OH:10].[O:11]=[O:12]\u003e\u003e[O:1]=[C:2]1[O:3][C@H:4]([CH2:5][OH:6])[C:7]([OH:8])=[C:9]1[OH:10].[OH:11][OH:12]",
          "rxn": "O=C1O[C@H](CO)[C@@H](O)[C@@H]1O.O=O\u003e\u003eO=C1O[C@H](CO)C(O)=C1O.OO",
          "original_id": "I/1036",
          "pubmed_ids": "[]"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0,
        "pubmed_ids": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 3138,
          "unique": 3138,
          "top": [
            {
              "value": "[CH2:1]=[CH:2][CH2:3][C:4](=[O:5])[S:6][CH2:7][CH2:8][N:9]=[C:10]([OH:11])[CH2:12][CH2:13][N:14]=[C:15]([OH:16])[C@H:17]([OH:18])[C:19]([CH3:20])([CH3:21])[CH2:22][O:23][P:24](=[O:25])([OH:26])[O:27][P:28](=[O:29])([OH:30])[O:31][CH2:32][C@H:33]1[O:34][C@@H:35]([n:36]2[cH:37][n:38][c:39]3[c:40]([NH2:41])[n:42][cH:43][n:44][c:45]23)[C@H:46]([OH:47])[C@@H:48]1[O:49][P:50](=[O:51])([OH:52])[OH:53]\u003e\u003e[CH3:1]/[CH:2]=[CH:3]/[C:4](=[O:5])[S:6][CH2:7][CH2:8][N:9]=[C:10]([OH:11])[CH2:12][CH2:13][N:14]=[C:15]([OH:16])[C@H:17]([OH:18])[C:19]([CH3:20])([CH3:21])[CH2:22][O:23][P:24](=[O:25])([OH:26])[O:27][P:28](=[O:29])([OH:30])[O:31][CH2:32][C@H:33]1[O:34][C@@H:35]([n:36]2[cH:37][n:38][c:39]3[c:40]([NH2:41])[n:42][cH:43][n:44][c:45]23)[C@H:46]([OH:47])[C@@H:48]1[O:49][P:50](=[O:51])([OH:52])[OH:53]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([CH3:3])([CH2:4][OH:5])[C@@H:6]([OH:7])[C:8](=[O:9])[OH:10].[NH2:11][CH2:12][CH2:13][C:14](=[O:15])[OH:16].[NH2:17][c:18]1[n:19][cH:20][n:21][c:22]2[c:23]1[n:24][cH:25][n:26]2[C@@H:27]1[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([OH:34])[O:35][P:36](=[O:37])([OH:38])[O:39][P:40](=[O:41])([OH:42])[OH:43])[C@@H:44]([OH:45])[C@H:46]1[OH:47]\u003e\u003e[CH3:1][C:2]([CH3:3])([CH2:4][OH:5])[C@@H:6]([OH:7])[C:8]([OH:9])=[N:11][CH2:12][CH2:13][C:14](=[O:15])[OH:16].[NH2:17][c:18]1[n:19][cH:20][n:21][c:22]2[c:23]1[n:24][cH:25][n:26]2[C@@H:27]1[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:10])([OH:33])[OH:34])[C@@H:44]([OH:45])[C@H:46]1[OH:47].[O:35]=[P:36]([OH:37])([OH:38])[O:39][P:40](=[O:41])([OH:42])[OH:43]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([OH:3])=[N:4][C@H:5]1[C@@H:6]([O:7][P:8](=[O:9])([OH:10])[O:11][P:12](=[O:13])([OH:14])[O:15][CH2:16][C@H:17]2[O:18][C@@H:19]([n:20]3[cH:21][cH:22][c:23]([OH:24])[n:25][c:26]3=[O:27])[C@H:28]([OH:29])[C@@H:30]2[OH:31])[O:32][C@H:33]([CH2:34][OH:35])[C@@H:36]([OH:37])[C@@H:38]1[O:39][C@H:40]([CH3:41])[C:42]([OH:43])=[N:44][C@@H:45]([CH3:46])[C:47]([OH:48])=[N:49][C@H:50]([CH2:51][CH2:52][C:53]([OH:54])=[N:55][C@@H:56]([CH2:57][CH2:58][CH2:59][CH2:60][NH2:61])[C:62](=[O:63])[OH:64])[C:65](=[O:66])[OH:67].[CH3:68][C@@H:69]([NH2:70])[C:71]([OH:72])=[N:73][C@H:74]([CH3:75])[C:76](=[O:77])[OH:78].[NH2:79][c:80]1[n:81][cH:82][n:83][c:84]2[c:85]1[n:86][cH:87][n:88]2[C@@H:89]1[O:90][C@H:91]([CH2:92][O:93][P:94](=[O:95])([OH:96])[O:97][P:98](=[O:99])([OH:100])[O:101][P:102](=[O:103])([OH:104])[OH:105])[C@@H:106]([OH:107])[C@H:108]1[OH:109]\u003e\u003e[CH3:1][C:2]([OH:3])=[N:4][C@H:5]1[C@@H:6]([O:7][P:8](=[O:9])([OH:10])[O:11][P:12](=[O:13])([OH:14])[O:15][CH2:16][C@H:17]2[O:18][C@@H:19]([n:20]3[cH:21][cH:22][c:23]([OH:24])[n:25][c:26]3=[O:27])[C@H:28]([OH:29])[C@@H:30]2[OH:31])[O:32][C@H:33]([CH2:34][OH:35])[C@@H:36]([OH:37])[C@@H:38]1[O:39][C@H:40]([CH3:41])[C:42]([OH:43])=[N:44][C@@H:45]([CH3:46])[C:47]([OH:48])=[N:49][C@H:50]([CH2:51][CH2:52][C:53]([OH:54])=[N:55][C@@H:56]([CH2:57][CH2:58][CH2:59][CH2:60][NH2:61])[C:62]([OH:63])=[N:70][C@H:69]([CH3:68])[C:71]([OH:72])=[N:73][C@H:74]([CH3:75])[C:76](=[O:77])[OH:78])[C:65](=[O:66])[OH:67].[NH2:79][c:80]1[n:81][cH:82][n:83][c:84]2[c:85]1[n:86][cH:87][n:88]2[C@@H:89]1[O:90][C@H:91]([CH2:92][O:93][P:94](=[O:95])([OH:96])[O:97][P:98](=[O:64])([OH:99])[OH:100])[C@@H:106]([OH:107])[C@H:108]1[OH:109].[O:101]=[P:102]([OH:103])([OH:104])[OH:105]",
              "count": 1
            },
            {
              "value": "[NH2:1][CH2:2][CH2:3][C:4](=[O:5])[OH:6].[NH2:7][C@@H:8]([CH2:9][c:10]1[cH:11][n:12][cH:13][nH:14]1)[C:15](=[O:16])[OH:17].[NH2:18][c:19]1[n:20][cH:21][n:22][c:23]2[c:24]1[n:25][cH:26][n:27]2[C@@H:28]1[O:29][C@H:30]([CH2:31][O:32][P:33](=[O:34])([OH:35])[O:36][P:37](=[O:38])([OH:39])[O:40][P:41](=[O:42])([OH:43])[OH:44])[C@@H:45]([OH:46])[C@H:47]1[OH:48]\u003e\u003e[NH2:1][CH2:2][CH2:3][C:4]([OH:5])=[N:7][C@@H:8]([CH2:9][c:10]1[cH:11][n:12][cH:13][nH:14]1)[C:15](=[O:16])[OH:17].[NH2:18][c:19]1[n:20][cH:21][n:22][c:23]2[c:24]1[n:25][cH:26][n:27]2[C@@H:28]1[O:29][C@H:30]([CH2:31][O:32][P:33](=[O:34])([OH:35])[O:36][P:37](=[O:6])([OH:38])[OH:39])[C@@H:45]([OH:46])[C@H:47]1[OH:48].[O:40]=[P:41]([OH:42])([OH:43])[OH:44]",
              "count": 1
            },
            {
              "value": "[O:1]=[C:2]1[O:3][C@H:4]([CH2:5][OH:6])[C@@H:7]([OH:8])[C@@H:9]1[OH:10].[O:11]=[O:12]\u003e\u003e[O:1]=[C:2]1[O:3][C@H:4]([CH2:5][OH:6])[C:7]([OH:8])=[C:9]1[OH:10].[OH:11][OH:12]",
              "count": 1
            },
            {
              "value": "[CH3:1][O:2][c:3]1[cH:4][c:5]([CH2:6][OH:7])[cH:8][cH:9][c:10]1[OH:11].[O:12]=[O:13]\u003e\u003e[CH3:1][O:2][c:3]1[cH:4][c:5]([CH:6]=[O:7])[cH:8][cH:9][c:10]1[OH:11].[OH:12][OH:13]",
              "count": 1
            },
            {
              "value": "[NH:1]=[c:2]1[n:3][c:4]([OH:5])[c:6]2[c:7]([nH:8]1)[NH:9][CH2:10][C:11]([CH2:12][NH:13][c:14]1[cH:15][cH:16][c:17]([C:18](=[O:19])[OH:20])[cH:21][cH:22]1)=[N:23]2.[NH2:24][C@@H:25]([CH2:26][CH2:27][C:28](=[O:29])[OH:30])[C:31](=[O:32])[OH:33].[NH2:34][c:35]1[n:36][cH:37][n:38][c:39]2[c:40]1[n:41][cH:42][n:43]2[C@@H:44]1[O:45][C@H:46]([CH2:47][O:48][P:49](=[O:50])([OH:51])[O:52][P:53](=[O:54])([OH:55])[O:56][P:57](=[O:58])([OH:59])[OH:60])[C@@H:61]([OH:62])[C@H:63]1[OH:64]\u003e\u003e[NH:1]=[c:2]1[n:3][c:4]([OH:5])[c:6]2[c:7]([nH:8]1)[NH:9][CH2:10][C:11]([CH2:12][NH:13][c:14]1[cH:15][cH:16][c:17]([C:18](=[O:19])[NH:24][C@@H:25]([CH2:26][CH2:27][C:28](=[O:29])[OH:30])[C:31](=[O:32])[OH:33])[cH:21][cH:22]1)=[N:23]2.[NH2:34][c:35]1[n:36][cH:37][n:38][c:39]2[c:40]1[n:41][cH:42][n:43]2[C@@H:44]1[O:45][C@H:46]([CH2:47][O:48][P:49](=[O:50])([OH:51])[O:52][P:53](=[O:20])([OH:54])[OH:55])[C@@H:61]([OH:62])[C@H:63]1[OH:64].[O:56]=[P:57]([OH:58])([OH:59])[OH:60]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([OH:3])=[N:4][C@H:5]1[C@@H:6]([O:7][P:8](=[O:9])([OH:10])[O:11][P:12](=[O:13])([OH:14])[O:15][CH2:16][C@H:17]2[O:18][C@@H:19]([n:20]3[cH:21][cH:22][c:23]([OH:24])[n:25][c:26]3=[O:27])[C@H:28]([OH:29])[C@@H:30]2[OH:31])[O:32][C@H:33]([CH2:34][OH:35])[C@@H:36]([OH:37])[C@@H:38]1[O:39][C@H:40]([CH3:41])[C:42]([OH:43])=[N:44][C@@H:45]([CH3:46])[C:47]([OH:48])=[N:49][C@H:50]([CH2:51][CH2:52][C:53](=[O:54])[OH:55])[C:56](=[O:57])[OH:58].[NH2:59][C@H:60]([CH2:61][CH2:62][CH2:63][C@H:64]([NH2:65])[C:66](=[O:67])[OH:68])[C:69](=[O:70])[OH:71].[NH2:72][c:73]1[n:74][cH:75][n:76][c:77]2[c:78]1[n:79][cH:80][n:81]2[C@@H:82]1[O:83][C@H:84]([CH2:85][O:86][P:87](=[O:88])([OH:89])[O:90][P:91](=[O:92])([OH:93])[O:94][P:95](=[O:96])([OH:97])[OH:98])[C@@H:99]([OH:100])[C@H:101]1[OH:102]\u003e\u003e[CH3:1][C:2]([OH:3])=[N:4][C@H:5]1[C@@H:6]([O:7][P:8](=[O:9])([OH:10])[O:11][P:12](=[O:13])([OH:14])[O:15][CH2:16][C@H:17]2[O:18][C@@H:19]([n:20]3[cH:21][cH:22][c:23]([OH:24])[n:25][c:26]3=[O:27])[C@H:28]([OH:29])[C@@H:30]2[OH:31])[O:32][C@H:33]([CH2:34][OH:35])[C@@H:36]([OH:37])[C@@H:38]1[O:39][C@H:40]([CH3:41])[C:42]([OH:43])=[N:44][C@@H:45]([CH3:46])[C:47]([OH:48])=[N:49][C@H:50]([CH2:51][CH2:52][C:53]([OH:54])=[N:59][C@@H:60]([CH2:61][CH2:62][CH2:63][C@@H:64]([NH2:65])[C:66](=[O:67])[OH:68])[C:69](=[O:70])[OH:71])[C:56](=[O:57])[OH:58].[NH2:72][c:73]1[n:74][cH:75][n:76][c:77]2[c:78]1[n:79][cH:80][n:81]2[C@@H:82]1[O:83][C@H:84]([CH2:85][O:86][P:87](=[O:88])([OH:89])[O:90][P:91](=[O:55])([OH:92])[OH:93])[C@@H:99]([OH:100])[C@H:101]1[OH:102].[O:94]=[P:95]([OH:96])([OH:97])[OH:98]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "C=CCC(=O)SCCN=C(O)CCN=C(O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O\u003e\u003eC/C=C/C(=O)SCCN=C(O)CCN=C(O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O",
      "depiction": "_static/catalog-reactions/aam-brenda.svg"
    },
    {
      "id": "aam/ecoli",
      "task": "aam",
      "name": "ecoli",
      "title": "E. coli atom mapping",
      "description": "Biochemical atom-mapping benchmark derived from E. coli reactions.",
      "benchmark_role": "Compare mapper outputs with curated biochemical reference mappings.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "beier2026computing"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 273,
      "size": 95991,
      "sha256": "d38436457c5f5d82149981005a2c39d289d56467fb45ffdeb294f0c62b631866",
      "columns": [
        "r_id",
        "ground_truth",
        "reactions",
        "rxn_mapper",
        "graphormer",
        "local_mapper",
        "rdt",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactions": {
          "role": "reaction",
          "description": "Reaction SMILES string retained under the upstream plural field name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by RXNMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "graphormer": {
          "role": "prediction",
          "description": "Mapping predicted by Graphormer.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "local_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by LocalMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rdt": {
          "role": "prediction",
          "description": "Mapping predicted by RDT.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "ecoli_1",
          "ground_truth": "[O:1]=[C:2]([O-:3])[C:4](=[O:5])[CH2:6][CH2:7][C:8](=[O:9])[O-:10].[O:11]=[C:12]([OH:13])[CH:14]([NH2:15])[CH2:16][CH:17]([CH3:18])[CH3:19]\u003e\u003e[O:1]=[C:2]([O-:3])[CH:4]([CH2:6][CH2:7][C:8](=[O:9])[O-:10])[NH3+:15].[O:5]=[C:14]([C:12](=[O:11])[O-:13])[CH2:16][CH:17]([CH3:18])[CH3:19]",
          "reactions": "O=C([O-])C(=O)CCC(=O)[O-].O=C(O)C(N)CC(C)C\u003e\u003eO=C([O-])C(CCC(=O)[O-])[NH3+].O=C(C(=O)[O-])CC(C)C",
          "rxn_mapper": "[O:14]=[C:13]([O-:15])[C:12](=[O:11])[CH2:5][CH2:6][C:7](=[O:8])[O-:9].[O:1]=[C:2]([OH:3])[CH:4]([NH2:10])[CH2:16][CH:17]([CH3:18])[CH3:19]\u003e\u003e[O:1]=[C:2]([O-:3])[CH:4]([CH2:5][CH2:6][C:7](=[O:8])[O-:9])[NH3+:10].[O:11]=[C:12]([C:13](=[O:14])[O-:15])[CH2:16][CH:17]([CH3:18])[CH3:19]",
          "graphormer": "[CH3:18][CH:17]([CH3:19])[CH2:16][CH:14]([NH2:15])[C:12]([OH:13])=[O:11].[O:1]=[C:2]([C:4](=[O:5])[CH2:6][CH2:7][C:8]([O-:10])=[O:9])[O-:3]\u003e\u003e[CH3:18][CH:17]([CH3:19])[CH2:16][C:14](=[O:5])[C:12](=[O:11])[O-:13].[NH3+:15][CH:4]([CH2:6][CH2:7][C:8]([O-:10])=[O:9])[C:2]([O-:3])=[O:1]",
          "local_mapper": "[O:14]=[C:13]([O-:15])[C:12](=[O:11])[CH2:5][CH2:6][C:7](=[O:8])[O-:9].[O:1]=[C:2]([OH:3])[CH:4]([NH2:10])[CH2:16][CH:17]([CH3:19])[CH3:18]\u003e\u003e[O:1]=[C:2]([O-:3])[CH:4]([CH2:5][CH2:6][C:7](=[O:8])[O-:9])[NH3+:10].[O:11]=[C:12]([C:13](=[O:14])[O-:15])[CH2:16][CH:17]([CH3:18])[CH3:19]",
          "rdt": "[O:1]=[C:2]([O-:3])[C:4](=[O:5])[CH2:6][CH2:7][C:8](=[O:9])[O-:10].[O:11]=[C:12]([OH:13])[CH:14]([NH2:15])[CH2:16][CH:17]([CH3:18])[CH3:19]\u003e\u003e[O:1]=[C:2]([O-:3])[CH:4]([CH2:6][CH2:7][C:8](=[O:9])[O-:10])[NH3+:15].[C:12]([O-:13])([C:14](=[O:5])[CH2:16][CH:17]([CH3:18])[CH3:19])=[O:11]",
          "original_id": "ecoli_1"
        },
        {
          "r_id": "ecoli_2",
          "ground_truth": "[OH:1][C@H:3]([CH3:2])[CH2:4][OH:5]\u003e\u003e[OH2:1].[CH3:2][CH2:3][CH:4]=[O:5]",
          "reactions": "O[C@H](C)CO\u003e\u003eO.CCC=O",
          "rxn_mapper": "[OH:1][C@H:3]([CH3:2])[CH2:4][OH:5]\u003e\u003e[OH2:1].[CH3:2][CH2:3][CH:4]=[O:5]",
          "graphormer": "[C@@H:2]([CH2:4][OH:5])([OH:1])[CH3:3]\u003e\u003e[O:5]=[CH:4][CH2:2][CH3:3].[OH2:1]",
          "local_mapper": "[OH:1][C@H:3]([CH3:2])[CH2:4][OH:5]\u003e\u003e[OH2:1].[CH3:2][CH2:3][CH:4]=[O:5]",
          "rdt": "[OH:1][CH2:2][C@H:3]([OH:4])[CH3:5]\u003e\u003e[O:1]=[CH:2][CH2:3][CH3:5].[OH2:4]",
          "original_id": "ecoli_2"
        },
        {
          "r_id": "ecoli_3",
          "ground_truth": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9]\u003e\u003e[O:1]=[C:2]([O-:3])[CH2:4][NH3+:5].[CH:6](=[O:7])[CH2:8][OH:9]",
          "reactions": "O=C([O-])[C@@H]([NH3+])[C@H](O)CO\u003e\u003eO=C([O-])C[NH3+].C(=O)CO",
          "rxn_mapper": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9]\u003e\u003e[O:1]=[C:2]([O-:3])[CH2:4][NH3+:5].[CH:6](=[O:7])[CH2:8][OH:9]",
          "graphormer": "[O-:3][C:2]([C@H:4]([C@@H:6]([CH2:8][OH:9])[OH:7])[NH3+:5])=[O:1]\u003e\u003e[O-:3][C:2]([CH2:4][NH3+:5])=[O:1].[O:7]=[CH:6][CH2:8][OH:9]",
          "local_mapper": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9]\u003e\u003e[O:1]=[C:2]([O-:3])[CH2:4][NH3+:5].[CH:6](=[O:7])[CH2:8][OH:9]",
          "rdt": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9]\u003e\u003e[O:1]=[C:2]([O-:3])[CH2:4][NH3+:5].[CH:6](=[O:7])[CH2:8][OH:9]",
          "original_id": "ecoli_3"
        },
        {
          "r_id": "ecoli_4",
          "ground_truth": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][O:9][P:10](=[O:11])([O-:12])[O-:13].[OH2:14]\u003e\u003e[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9].[P:10](=[O:11])([O-:12])([O-:13])[OH:14]",
          "reactions": "O=C([O-])[C@@H]([NH3+])[C@H](O)COP(=O)([O-])[O-].O\u003e\u003eO=C([O-])[C@@H]([NH3+])[C@H](O)CO.P(=O)([O-])([O-])O",
          "rxn_mapper": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][O:9][P:10](=[O:11])([O-:12])[O-:14].[OH2:13]\u003e\u003e[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9].[P:10](=[O:11])([O-:12])([O-:13])[OH:14]",
          "graphormer": "[O-:12][P:10]([O-:13])(=[O:11])[O:9][CH2:8][C@@H:6]([OH:7])[C@@H:4]([C:2](=[O:1])[O-:3])[NH3+:5].[OH2:14]\u003e\u003e[O-:12][P:10]([O-:14])([OH:13])=[O:11].[O-:3][C:2]([C@H:4]([C@@H:6]([CH2:8][OH:9])[OH:7])[NH3+:5])=[O:1]",
          "local_mapper": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][O:9][P:10](=[O:11])([O-:13])[O-:12].[OH2:14]\u003e\u003e[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9].[P:10](=[O:11])([O-:12])([O-:13])[OH:14]",
          "rdt": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][O:9][P:10](=[O:11])([O-:12])[O-:13].[OH2:14]\u003e\u003e[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[C@H:6]([OH:7])[CH2:8][OH:9].[P:10](=[O:11])([O-:12])([O-:13])[OH:14]",
          "original_id": "ecoli_4"
        },
        {
          "r_id": "ecoli_5",
          "ground_truth": "[CH3:1][C@H:2]1[O:3][C@@H:4]([n:16]2[c:15]3[n:14][cH:13][n:12][c:11]([NH2:10])[c:19]3[n:18][cH:17]2)[C@H:6]([OH:7])[C@@H:8]1[OH:9].[OH2:5]\u003e\u003e[CH3:1][C@H:2]1[O:3][C@@H:4]([OH:5])[CH:6]([OH:7])[C@@H:8]1[OH:9].[NH2:10][c:11]1[n:12][cH:13][n:14][c:15]2[nH:16][cH:17][n:18][c:19]12",
          "reactions": "C[C@H]1O[C@@H]([n]2[c]3[n][cH][n][c](N)[c]3[n][cH]2)[C@H](O)[C@@H]1O.O\u003e\u003eC[C@H]1O[C@@H](O)C(O)[C@@H]1O.N[c]1[n][cH][n][c]2[nH][cH][n][c]12",
          "rxn_mapper": "[CH3:1][C@H:2]1[O:3][C@@H:4]([n:16]2[c:15]3[n:14][cH:13][n:12][c:11]([NH2:10])[c:19]3[n:18][cH:17]2)[C@H:6]([OH:7])[C@@H:8]1[OH:9].[OH2:5]\u003e\u003e[CH3:1][C@H:2]1[O:3][C@@H:4]([OH:5])[CH:6]([OH:7])[C@@H:8]1[OH:9].[NH2:10][c:11]1[n:12][cH:13][n:14][c:15]2[nH:16][cH:17][n:18][c:19]12",
          "graphormer": "[OH2:19].[c:10]1([c:12]2[c:6]([n:7][cH:8][n:9]1)[n:5]([cH:14][n:13]2)[C@@H:4]1[O:3][C@@H:2]([C@H:17]([C@H:15]1[OH:16])[OH:18])[CH3:1])[NH2:11]\u003e\u003e[C@H:4]1([OH:19])[CH:15]([C@@H:17]([C@@H:2]([CH3:1])[O:3]1)[OH:18])[OH:16].[c:6]12[n:7][cH:8][n:9][c:10]([NH2:11])[c:12]1[n:13][cH:14][nH:5]2",
          "local_mapper": "[CH3:1][C@H:2]1[O:3][C@@H:4]([n:16]2[c:15]3[n:14][cH:13][n:12][c:11]([NH2:10])[c:19]3[n:18][cH:17]2)[C@H:6]([OH:7])[C@@H:8]1[OH:9].[OH2:5]\u003e\u003e[CH3:1][C@H:2]1[O:3][C@@H:4]([OH:5])[CH:6]([OH:7])[C@@H:8]1[OH:9].[NH2:10][c:11]1[n:12][cH:13][n:14][c:15]2[nH:16][cH:17][n:18][c:19]12",
          "rdt": "[OH:1][C@@H:2]1[C@H:3]([OH:4])[C@H:5]([O:6][C@H:7]1[n:8]2[cH:9][n:10][c:11]3[c:12]([n:13][cH:14][n:15][c:16]23)[NH2:17])[CH3:18].[OH2:19]\u003e\u003e[cH:9]1[n:10][c:11]2[c:12]([n:13][cH:14][n:15][c:16]2[nH:8]1)[NH2:17].[OH:1][CH:2]1[C@H:3]([OH:4])[C@@H:5]([CH3:18])[O:6][C@H:7]1[OH:19]",
          "original_id": "ecoli_5"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "reactions": 0,
        "rxn_mapper": 0,
        "graphormer": 0,
        "local_mapper": 0,
        "rdt": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 273,
          "unique": 220,
          "top": [
            {
              "value": "[O:1]=[P:2]([O-:3])([O-:4])[O:5][CH2:6][C@H:7]1[O:8][C@:9]([OH:10])([CH2:11][O:12][P:13](=[O:14])([O-:15])[O-:16])[C@@H:17]([OH:18])[C@@H:19]1[OH:20]\u003e\u003e[O:1]=[P:2]([O-:3])([O-:4])[O:5][CH2:6][C:7](=[O:8])[CH2:19][OH:20].[CH:9]([OH:10])([CH2:11][O:12][P:13](=[O:14])([OH:15])[OH:16])[CH:17]=[O:18]",
              "count": 2
            },
            {
              "value": "[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O:23][P:24](=[O:25])([O-:26])[O-:27])[C@@H:28]([OH:29])[C@H:30]1[OH:31].[O-:32][CH:33]=[O:34].[NH3+:35][CH2:36][C:37](=[O:38])[NH:39][C@@H:40]1[O:41][C@H:42]([CH2:43][O:44][P:45](=[O:46])([O-:47])[O-:48])[C@@H:49]([OH:50])[C@H:51]1[OH:52]\u003e\u003e[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O-:23])[C@@H:28]([OH:29])[C@H:30]1[OH:31].[CH:33](=[O:34])[NH:35][CH2:36][C:37](=[O:38])[NH:39][C@@H:40]1[O:41][C@H:42]([CH2:43][O:44][P:45](=[O:46])([O-:47])[O-:48])[C@@H:49]([OH:50])[C@H:51]1[OH:52].[P:24]([OH:25])(=[O:26])([O-:27])[O-:32]",
              "count": 2
            },
            {
              "value": "[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O:23][P:24](=[O:25])([O-:26])[O-:27])[C@@H:28]([OH:29])[C@H:30]1[OH:31].[NH3+:32][C@@H:33]([CH2:34][CH2:35][C:36](=[O:37])[O-:38])[C:39](=[O:40])[O-:41].[NH4+:42]\u003e\u003e[NH2:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[n:8][cH:9][n:10]2[C@@H:11]1[O:12][C@H:13]([CH2:14][O:15][P:16](=[O:17])([O-:18])[O:19][P:20](=[O:21])([O-:22])[O-:23])[C@@H:28]([OH:29])[C@H:30]1[OH:31].[NH3+:32][C@@H:33]([CH2:34][CH2:35][C:36](=[O:37])[NH2:42])[C:39](=[O:40])[O-:41].[P:24]([OH:25])(=[O:26])([O-:27])[O-:38]",
              "count": 2
            },
            {
              "value": "[NH3+:1][C@@H:2]([CH2:3][CH2:4][C:5](=[O:6])[O-:7])[C:9](=[O:8])[O-:10]\u003e\u003e[NH3+:1][CH2:2][CH2:3][CH2:4][C:5](=[O:6])[O-:7].[O:8]=[C:9]=[O:10]",
              "count": 2
            },
            {
              "value": "[O:1]=[C:2]([NH2:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:36])[n:32][cH:33][n:34][c:35]45)[C@H:37]([OH:38])[C@@H:39]3[OH:40])[C@@H:41]([OH:42])[C@H:43]2[OH:44])[cH:9]1.[O:45]=[C:46]([O-:47])[CH2:48][CH2:49][C@@H:50]([C:51](=[O:52])[O-:53])[NH3+:54].[OH2:55]\u003e\u003e[O:1]=[C:2]([NH2:3])[C:4]1=[CH:9][N:8]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:36])[n:32][cH:33][n:34][c:35]45)[C@H:37]([OH:38])[C@@H:39]3[OH:40])[C@@H:41]([OH:42])[C@H:43]2[OH:44])[CH:7]=[CH:6][CH2:5]1.[O:45]=[C:46]([O-:47])[C:48]([CH2:49][CH2:50][C:51](=[O:52])[O-:53])=[O:55].[NH4+:54]",
              "count": 2
            },
            {
              "value": "[O:1]=[C:2]([NH2:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:36])[n:32][cH:33][n:34][c:35]45)[C@H:37]([O:38][P:39](=[O:40])([O-:41])[O-:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[cH:9]1.[O:49]=[C:50]([O-:51])[CH2:52][CH2:53][C@@H:54]([C:55](=[O:56])[O-:57])[NH3+:58].[OH2:59]\u003e\u003e[O:1]=[C:2]([NH2:3])[C:4]1=[CH:9][N:8]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:36])[n:32][cH:33][n:34][c:35]45)[C@H:37]([O:38][P:39](=[O:40])([O-:41])[O-:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[CH:7]=[CH:6][CH2:5]1.[O:49]=[C:50]([O-:51])[C:52]([CH2:53][CH2:54][C:55](=[O:56])[O-:57])=[O:59].[NH4+:58]",
              "count": 2
            },
            {
              "value": "[CH:3](=[O:4])[C:5](=[O:6])[O-:7].[O:1]=[CH:2][C:9](=[O:8])[O-:10]\u003e\u003e[O:1]=[CH:2][CH:3]([OH:4])[C:5](=[O:6])[O-:7].[O:8]=[C:9]=[O:10]",
              "count": 2
            },
            {
              "value": "[OH:1][CH:2]([CH2:3][OH:4])[CH2:5][OH:6].[NH2:8][C:9](=[O:10])[c:11]1[cH:12][n+:13]([C@@H:14]2[O:15][C@H:16]([CH2:17][O:18][P:19](=[O:20])([O-:21])[O:22][P:23](=[O:24])([O-:25])[O:26][CH2:27][C@H:28]3[O:29][C@@H:30]([n:31]4[cH:32][n:33][c:34]5[c:35]([NH2:36])[n:37][cH:38][n:39][c:40]45)[C@H:41]([OH:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[cH:49][cH:50][cH:51]1\u003e\u003e[O:1]=[C:2]([CH2:3][OH:4])[CH2:5][OH:6].[NH2:8][C:9](=[O:10])[C:11]1=[CH:12][N:13]([C@@H:14]2[O:15][C@H:16]([CH2:17][O:18][P:19](=[O:20])([O-:21])[O:22][P:23](=[O:24])([O-:25])[O:26][CH2:27][C@H:28]3[O:29][C@@H:30]([n:31]4[cH:32][n:33][c:34]5[c:35]([NH2:36])[n:37][cH:38][n:39][c:40]45)[C@H:41]([OH:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[CH:49]=[CH:50][CH2:51]1",
              "count": 2
            }
          ]
        }
      },
      "reaction_column": "reactions",
      "reaction_text": "O=C([O-])C(=O)CCC(=O)[O-].O=C(O)C(N)CC(C)C\u003e\u003eO=C([O-])C(CCC(=O)[O-])[NH3+].O=C(C(=O)[O-])CC(C)C",
      "depiction": "_static/catalog-reactions/aam-ecoli.svg"
    },
    {
      "id": "aam/ehreact",
      "task": "aam",
      "name": "ehreact",
      "title": "EHreact atom mappings",
      "description": "Manually corrected atom-mapped reactions from the EHreact manuscript assay collection.",
      "benchmark_role": "Evaluate atom mapping and reaction-template methods across nine enzymatic and synthetic systems.",
      "license": "BSD-3-Clause",
      "license_spdx": "BSD-3-Clause",
      "license_url": "https://spdx.org/licenses/BSD-3-Clause.html",
      "redistribution_partition": "main",
      "citations": [
        "heid2021ehreact"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 939,
      "size": 73805,
      "sha256": "e085217180f396ad519eeaadf7602d39c7c374e5591b95bde85c0d8b57402124",
      "columns": [
        "r_id",
        "ground_truth",
        "rxn",
        "original_id",
        "system",
        "input",
        "input_type",
        "assay_labels",
        "n_assays",
        "n_active",
        "mapping_curated",
        "validated"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "system": {
          "role": "partition",
          "description": "EHreact enzyme or reaction system.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "input": {
          "role": "feature",
          "description": "Upstream query substrate or product representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "input_type": {
          "role": "provenance",
          "description": "Whether the upstream query represents a substrate or product.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "assay_labels": {
          "role": "target",
          "description": "JSON object containing all binary assay labels for a reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "n_assays": {
          "role": "summary",
          "description": "Number of assay labels associated with the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "n_active": {
          "role": "summary",
          "description": "Number of positive assay labels associated with the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "mapping_curated": {
          "role": "provenance",
          "description": "Dataset-level indicator that the atom mapping underwent upstream manual curation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "validated": {
          "role": "provenance",
          "description": "Row-level independent-validation status when provided by the upstream source.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "ground_truth": "[At:10][H:20].[H+:19].[c:1]1([H:21])[c:3]([C:4](=[O:5])[C:7]([H:24])([H:25])[H:26])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]\u003e\u003e[At+:10].[c:1]1([H:21])[c:3]([C:4]([O:5][H:19])([C:7]([H:24])([H:25])[H:26])[H:20])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]",
          "rxn": "CC(=O)c1ccccc1.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1.[At+]",
          "original_id": "0",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC=CC=C1C(C)=O",
          "input_type": "substrate",
          "assay_labels": "{\"E-1\": 0, \"E-2\": 0}",
          "n_assays": "2",
          "n_active": "0",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "1",
          "ground_truth": "[At:11][H:20].[H+:19].[O:1]=[C:10]([C:5]([H:22])([H:23])[H:24])[c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27]\u003e\u003e[At+:11].[O:1]([C:10]([C:5]([H:22])([H:23])[H:24])([c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27])[H:20])[H:19]",
          "rxn": "CC(=O)c1ccc(F)cc1.[AtH].[H+]\u003e\u003eCC(O)c1ccc(F)cc1.[At+]",
          "original_id": "1",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC(=CC=C1C(C)=O)F",
          "input_type": "substrate",
          "assay_labels": "{\"E-1\": 0, \"E-2\": 1}",
          "n_assays": "2",
          "n_active": "1",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "2",
          "ground_truth": "[At:11][H:20].[H+:19].[c:1]1([C:5](=[O:7])[C:8]([H:23])([H:24])[H:25])[c:2]([H:21])[c:3]([Br:4])[c:6]([H:22])[c:9]([H:26])[c:10]1[H:27]\u003e\u003e[At+:11].[c:1]1([C:5]([O:7][H:19])([C:8]([H:23])([H:24])[H:25])[H:20])[c:2]([H:21])[c:3]([Br:4])[c:6]([H:22])[c:9]([H:26])[c:10]1[H:27]",
          "rxn": "CC(=O)c1cccc(Br)c1.[AtH].[H+]\u003e\u003eCC(O)c1cccc(Br)c1.[At+]",
          "original_id": "2",
          "system": "alcoholdehydrogenase",
          "input": "C1=C(C=CC=C1C(C)=O)Br",
          "input_type": "substrate",
          "assay_labels": "{\"E-1\": 0, \"E-2\": 1}",
          "n_assays": "2",
          "n_active": "1",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "3",
          "ground_truth": "[At:11][H:20].[H+:19].[c:1]1([H:21])[c:2]([Br:3])[c:4]([C:5](=[O:6])[C:9]([H:24])([H:25])[H:26])[c:7]([H:22])[c:8]([H:23])[c:10]1[H:27]\u003e\u003e[At+:11].[c:1]1([H:21])[c:2]([Br:3])[c:4]([C:5]([O:6][H:19])([C:9]([H:24])([H:25])[H:26])[H:20])[c:7]([H:22])[c:8]([H:23])[c:10]1[H:27]",
          "rxn": "CC(=O)c1ccccc1Br.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1Br.[At+]",
          "original_id": "3",
          "system": "alcoholdehydrogenase",
          "input": "C1(=CC=CC=C1C(C)=O)Br",
          "input_type": "substrate",
          "assay_labels": "{\"E-1\": 0, \"E-2\": 0}",
          "n_assays": "2",
          "n_active": "0",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "4",
          "ground_truth": "[At:11][H:20].[H+:19].[O:1]=[C:10]([C:5]([H:22])([H:23])[H:24])[c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([Br:4])[c:2]([H:21])[c:9]1[H:27]\u003e\u003e[At+:11].[O:1]([C:10]([C:5]([H:22])([H:23])[H:24])([c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([Br:4])[c:2]([H:21])[c:9]1[H:27])[H:20])[H:19]",
          "rxn": "CC(=O)c1ccc(Br)cc1.[AtH].[H+]\u003e\u003eCC(O)c1ccc(Br)cc1.[At+]",
          "original_id": "4",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC(=CC=C1C(C)=O)Br",
          "input_type": "substrate",
          "assay_labels": "{\"E-1\": 0, \"E-2\": 1}",
          "n_assays": "2",
          "n_active": "1",
          "mapping_curated": "True",
          "validated": ""
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0,
        "system": 0,
        "input": 0,
        "input_type": 0,
        "assay_labels": 0,
        "n_assays": 0,
        "n_active": 0,
        "mapping_curated": 0,
        "validated": 939
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 939,
          "unique": 741,
          "top": [
            {
              "value": "[F:13][B-:17]([F:14])([F:15])[C:16]([H:26])([H:27])[H:28].[n:1]1[c:5]([H:20])[c:7]([H:22])[c:11]([H:25])[n:12]1-[c:10]1[c:2]([H:19])[c:3]([Br:4])[c:6]([H:21])[c:8]([H:23])[c:9]1[H:24]\u003e\u003e[Br:4][B-:17]([F:13])([F:14])[F:15].[n:1]1[c:5]([H:20])[c:7]([H:22])[c:11]([H:25])[n:12]1-[c:10]1[c:2]([H:19])[c:3]([C:16]([H:26])([H:27])[H:28])[c:6]([H:21])[c:8]([H:23])[c:9]1[H:24]",
              "count": 2
            },
            {
              "value": "[C:1]1([H:22])([H:23])[C:7]([H:27])([H:28])[N:10]([C:14]([H:36])([H:37])[H:38])[C:11]([H:30])([H:31])[C:13]([H:34])([H:35])[N:15]1[C:12]([c:8]1[c:6]([H:26])[c:5]([H:25])[c:3]([Br:4])[c:2]([H:24])[c:9]1[H:29])([H:32])[H:33].[F:16][B-:20]([F:17])([F:18])[C:19]([H:39])([H:40])[H:41]\u003e\u003e[Br:4][B-:20]([F:16])([F:17])[F:18].[C:1]1([H:22])([H:23])[C:7]([H:27])([H:28])[N:10]([C:14]([H:36])([H:37])[H:38])[C:11]([H:30])([H:31])[C:13]([H:34])([H:35])[N:15]1[C:12]([c:8]1[c:6]([H:26])[c:5]([H:25])[c:3]([C:19]([H:39])([H:40])[H:41])[c:2]([H:24])[c:9]1[H:29])([H:32])[H:33]",
              "count": 2
            },
            {
              "value": "[C:1]([C:6]([H:30])([H:31])[H:32])([C:13]([H:37])([H:38])[H:39])([C:16]([H:40])([H:41])[H:42])[O:22][C:18]([C:15]([N:14]1[C:12]([H:35])([H:36])[C:11]([C:21]([H:49])([H:50])[H:51])([H:34])[N:10]([c:4]2[n:3][c:2]([H:29])[c:8]([Br:9])[c:7]([H:33])[n:5]2)[C:20]([H:47])([H:48])[C:19]1([H:45])[H:46])=[O:17])([H:43])[H:44].[F:23][B-:27]([F:24])([F:25])[C:26]([H:52])([H:53])[H:54]\u003e\u003e[Br:9][B-:27]([F:23])([F:24])[F:25].[C:1]([C:6]([H:30])([H:31])[H:32])([C:13]([H:37])([H:38])[H:39])([C:16]([H:40])([H:41])[H:42])[O:22][C:18]([C:15]([N:14]1[C:12]([H:35])([H:36])[C:11]([C:21]([H:49])([H:50])[H:51])([H:34])[N:10]([c:4]2[n:3][c:2]([H:29])[c:8]([C:26]([H:52])([H:53])[H:54])[c:7]([H:33])[n:5]2)[C:20]([H:47])([H:48])[C:19]1([H:45])[H:46])=[O:17])([H:43])[H:44]",
              "count": 2
            },
            {
              "value": "[F:16][B-:20]([F:17])([F:18])[C:19]([H:29])([H:30])[H:31].[c:1]1([H:22])[c:2]([Br:3])[c:4]([H:23])[n:5]2[c:6]3[c:8]([n:9][c:12]2[c:13]1[H:26])[C:15]([H:27])([H:28])[O:14][C:11]([H:24])([H:25])[C:7]3=[O:10]\u003e\u003e[Br:3][B-:20]([F:16])([F:17])[F:18].[c:1]1([H:22])[c:2]([C:19]([H:29])([H:30])[H:31])[c:4]([H:23])[n:5]2[c:6]3[c:8]([n:9][c:12]2[c:13]1[H:26])[C:15]([H:27])([H:28])[O:14][C:11]([H:24])([H:25])[C:7]3=[O:10]",
              "count": 2
            },
            {
              "value": "[C:13]([B-:14]([F:15])([F:16])[F:17])([C:18]([H:29])([H:30])[H:31])([C:19]([H:32])([H:33])[H:34])[H:28].[n:1]1[c:5]([H:22])[c:7]([H:24])[c:11]([H:27])[n:12]1-[c:10]1[c:2]([H:21])[c:3]([Br:4])[c:6]([H:23])[c:8]([H:25])[c:9]1[H:26]\u003e\u003e[Br:4][B-:14]([F:15])([F:16])[F:17].[n:1]1[c:5]([H:22])[c:7]([H:24])[c:11]([H:27])[n:12]1-[c:10]1[c:2]([H:21])[c:3]([C:13]([C:18]([H:29])([H:30])[H:31])([C:19]([H:32])([H:33])[H:34])[H:28])[c:6]([H:23])[c:8]([H:25])[c:9]1[H:26]",
              "count": 2
            },
            {
              "value": "[C:13]([Br:14])([C:15]([H:25])([H:26])[H:27])([C:16]([H:28])([H:29])[H:30])[H:24].[n:1]1[c:5]([H:18])[c:7]([H:20])[c:11]([H:23])[n:12]1-[c:10]1[c:2]([H:17])[c:3]([Br:4])[c:6]([H:19])[c:8]([H:21])[c:9]1[H:22]\u003e\u003e[Br:4][Br:14].[n:1]1[c:5]([H:18])[c:7]([H:20])[c:11]([H:23])[n:12]1-[c:10]1[c:2]([H:17])[c:3]([C:13]([C:15]([H:25])([H:26])[H:27])([C:16]([H:28])([H:29])[H:30])[H:24])[c:6]([H:19])[c:8]([H:21])[c:9]1[H:22]",
              "count": 2
            },
            {
              "value": "[C:16]([Br:17])([C:18]([H:38])([H:39])[H:40])([C:19]([H:41])([H:42])[H:43])[H:37].[C:1]1([H:20])([H:21])[C:7]([H:25])([H:26])[N:10]([C:14]([H:34])([H:35])[H:36])[C:11]([H:28])([H:29])[C:13]([H:32])([H:33])[N:15]1[C:12]([c:8]1[c:6]([H:24])[c:5]([H:23])[c:3]([Br:4])[c:2]([H:22])[c:9]1[H:27])([H:30])[H:31]\u003e\u003e[Br:4][Br:17].[C:1]1([H:20])([H:21])[C:7]([H:25])([H:26])[N:10]([C:14]([H:34])([H:35])[H:36])[C:11]([H:28])([H:29])[C:13]([H:32])([H:33])[N:15]1[C:12]([c:8]1[c:6]([H:24])[c:5]([H:23])[c:3]([C:16]([C:18]([H:38])([H:39])[H:40])([C:19]([H:41])([H:42])[H:43])[H:37])[c:2]([H:22])[c:9]1[H:27])([H:30])[H:31]",
              "count": 2
            },
            {
              "value": "[C:16]([B-:17]([F:18])([F:19])[F:20])([C:21]([H:42])([H:43])[H:44])([C:22]([H:45])([H:46])[H:47])[H:41].[C:1]1([H:24])([H:25])[C:7]([H:29])([H:30])[N:10]([C:14]([H:38])([H:39])[H:40])[C:11]([H:32])([H:33])[C:13]([H:36])([H:37])[N:15]1[C:12]([c:8]1[c:6]([H:28])[c:5]([H:27])[c:3]([Br:4])[c:2]([H:26])[c:9]1[H:31])([H:34])[H:35]\u003e\u003e[Br:4][B-:17]([F:18])([F:19])[F:20].[C:1]1([H:24])([H:25])[C:7]([H:29])([H:30])[N:10]([C:14]([H:38])([H:39])[H:40])[C:11]([H:32])([H:33])[C:13]([H:36])([H:37])[N:15]1[C:12]([c:8]1[c:6]([H:28])[c:5]([H:27])[c:3]([C:16]([C:21]([H:42])([H:43])[H:44])([C:22]([H:45])([H:46])[H:47])[H:41])[c:2]([H:26])[c:9]1[H:31])([H:34])[H:35]",
              "count": 2
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CC(=O)c1ccccc1.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1.[At+]",
      "depiction": "_static/catalog-reactions/aam-ehreact.svg"
    },
    {
      "id": "aam/enzyme_map",
      "task": "aam",
      "name": "enzyme_map",
      "title": "EnzymeMap atom mapping",
      "description": "Enzymatic atom-mapping benchmark from the EnzymeMap reaction collection.",
      "benchmark_role": "Evaluate atom mapping at scale on enzymatic reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023enzymemap"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 47974,
      "size": 3818594,
      "sha256": "303e6638819a008f1442291443459795e9bb40b3cdea9e9da01732d05f20b807",
      "columns": [
        "r_id",
        "ground_truth",
        "rxn",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "ground_truth": "[CH3:1][CH:2]=[O:3].[H+].[NH2:4][C:5](=[O:6])[C:7]1=[CH:8][N:9]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([OH:17])[O:18][P:19](=[O:20])([OH:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:32])[n:33][cH:34][n:35][c:36]45)[C@H:37]([OH:38])[C@@H:39]3[OH:40])[C@@H:41]([OH:42]…",
          "rxn": "CC=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]\u003e\u003eCCO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1",
          "original_id": "0"
        },
        {
          "r_id": "1",
          "ground_truth": "[CH3:1][CH2:2][OH:3].[NH2:4][C:5](=[O:6])[c:7]1[cH:8][cH:9][cH:10][n+:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C@@H:4…",
          "rxn": "CCO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1\u003e\u003eCC=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]",
          "original_id": "1"
        },
        {
          "r_id": "2",
          "ground_truth": "[CH3:1][C:2](=[O:3])[CH:4]=[O:5].[H+].[NH2:6][C:7](=[O:8])[C:9]1=[CH:10][N:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C…",
          "rxn": "CC(=O)C=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]\u003e\u003eCC(=O)CO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1",
          "original_id": "25"
        },
        {
          "r_id": "3",
          "ground_truth": "[CH3:1][C:2](=[O:3])[CH2:4][OH:5].[NH2:6][C:7](=[O:8])[c:9]1[cH:10][cH:11][cH:12][n+:13]([C@@H:14]2[O:15][C@H:16]([CH2:17][O:18][P:19](=[O:20])([OH:21])[O:22][P:23](=[O:24])([OH:25])[O:26][CH2:27][C@H:28]3[O:29][C@@H:30]([n:31]4[cH:32][n:33][c:34]5[c:35]([NH2:36])[n:37][cH:38][n:39][c:40]45)[C@H:41]([OH:42])[C@@H:43]3…",
          "rxn": "CC(=O)CO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1\u003e\u003eCC(=O)C=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]",
          "original_id": "26"
        },
        {
          "r_id": "4",
          "ground_truth": "[NH2:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([C@@H:9]2[O:10][C@H:11]([CH2:12][O:13][P:14](=[O:15])([OH:16])[O:17][P:18](=[O:19])([OH:20])[O:21][CH2:22][C@H:23]3[O:24][C@@H:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[C@H:36]([OH:37])[C@@H:38]3[OH:39])[C@@H:40]([OH:41])[C@H:42]2[OH:…",
          "rxn": "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.O=C(O)C(=O)C[C@H](O)[C@H](O)CO\u003e\u003eNC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.O=C[C@@H](O)[C@@H](O)CC(=O)C(=O)O.[H+]",
          "original_id": "27"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 47974,
          "unique": 47974,
          "top": [
            {
              "value": "[CH3:1][CH:2]=[O:3].[H+].[NH2:4][C:5](=[O:6])[C:7]1=[CH:8][N:9]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([OH:17])[O:18][P:19](=[O:20])([OH:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:32])[n:33][cH:34][n:35][c:36]45)[C@H:37]([OH:38])[C@@H:39]3[OH:40])[C@@H:41]([OH:42])[C@H:43]2[OH:44])[CH:45]=[CH:46][CH2:47]1\u003e\u003e[CH3:1][CH2:2][OH:3].[NH2:4][C:5](=[O:6])[c:7]1[cH:8][n+:9]([C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([OH:17])[O:18][P:19](=[O:20])([OH:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([NH2:32])[n:33][cH:34][n:35][c:36]45)[C@H:37]([OH:38])[C@@H:39]3[OH:40])[C@@H:41]([OH:42])[C@H:43]2[OH:44])[cH:45][cH:46][cH:47]1",
              "count": 1
            },
            {
              "value": "[CH3:1][CH2:2][OH:3].[NH2:4][C:5](=[O:6])[c:7]1[cH:8][cH:9][cH:10][n+:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C@@H:43]([OH:44])[C@H:45]2[OH:46])[cH:47]1\u003e\u003e[CH3:1][CH:2]=[O:3].[H+].[NH2:4][C:5](=[O:6])[C:7]1=[CH:47][N:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C@@H:43]([OH:44])[C@H:45]2[OH:46])[CH:10]=[CH:9][CH2:8]1",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2](=[O:3])[CH:4]=[O:5].[H+].[NH2:6][C:7](=[O:8])[C:9]1=[CH:10][N:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C@@H:43]([OH:44])[C@H:45]2[OH:46])[CH:47]=[CH:48][CH2:49]1\u003e\u003e[CH3:1][C:2](=[O:3])[CH2:4][OH:5].[NH2:6][C:7](=[O:8])[c:9]1[cH:10][n+:11]([C@@H:12]2[O:13][C@H:14]([CH2:15][O:16][P:17](=[O:18])([OH:19])[O:20][P:21](=[O:22])([OH:23])[O:24][CH2:25][C@H:26]3[O:27][C@@H:28]([n:29]4[cH:30][n:31][c:32]5[c:33]([NH2:34])[n:35][cH:36][n:37][c:38]45)[C@H:39]([OH:40])[C@@H:41]3[OH:42])[C@@H:43]([OH:44])[C@H:45]2[OH:46])[cH:47][cH:48][cH:49]1",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2](=[O:3])[CH2:4][OH:5].[NH2:6][C:7](=[O:8])[c:9]1[cH:10][cH:11][cH:12][n+:13]([C@@H:14]2[O:15][C@H:16]([CH2:17][O:18][P:19](=[O:20])([OH:21])[O:22][P:23](=[O:24])([OH:25])[O:26][CH2:27][C@H:28]3[O:29][C@@H:30]([n:31]4[cH:32][n:33][c:34]5[c:35]([NH2:36])[n:37][cH:38][n:39][c:40]45)[C@H:41]([OH:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[cH:49]1\u003e\u003e[CH3:1][C:2](=[O:3])[CH:4]=[O:5].[H+].[NH2:6][C:7](=[O:8])[C:9]1=[CH:49][N:13]([C@@H:14]2[O:15][C@H:16]([CH2:17][O:18][P:19](=[O:20])([OH:21])[O:22][P:23](=[O:24])([OH:25])[O:26][CH2:27][C@H:28]3[O:29][C@@H:30]([n:31]4[cH:32][n:33][c:34]5[c:35]([NH2:36])[n:37][cH:38][n:39][c:40]45)[C@H:41]([OH:42])[C@@H:43]3[OH:44])[C@@H:45]([OH:46])[C@H:47]2[OH:48])[CH:12]=[CH:11][CH2:10]1",
              "count": 1
            },
            {
              "value": "[NH2:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([C@@H:9]2[O:10][C@H:11]([CH2:12][O:13][P:14](=[O:15])([OH:16])[O:17][P:18](=[O:19])([OH:20])[O:21][CH2:22][C@H:23]3[O:24][C@@H:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[C@H:36]([OH:37])[C@@H:38]3[OH:39])[C@@H:40]([OH:41])[C@H:42]2[OH:43])[cH:44]1.[O:45]=[C:46]([OH:47])[C:48](=[O:49])[CH2:50][C@H:51]([OH:52])[C@H:53]([OH:54])[CH2:55][OH:56]\u003e\u003e[H+].[NH2:1][C:2](=[O:3])[C:4]1=[CH:44][N:8]([C@@H:9]2[O:10][C@H:11]([CH2:12][O:13][P:14](=[O:15])([OH:16])[O:17][P:18](=[O:19])([OH:20])[O:21][CH2:22][C@H:23]3[O:24][C@@H:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[C@H:36]([OH:37])[C@@H:38]3[OH:39])[C@@H:40]([OH:41])[C@H:42]2[OH:43])[CH:7]=[CH:6][CH2:5]1.[O:45]=[C:46]([OH:47])[C:48](=[O:49])[CH2:50][C@H:51]([OH:52])[C@H:53]([OH:54])[CH:55]=[O:56]",
              "count": 1
            },
            {
              "value": "[H+].[NH2:1][C:2](=[O:3])[C:4]1=[CH:5][N:6]([C@@H:7]2[O:8][C@H:9]([CH2:10][O:11][P:12](=[O:13])([OH:14])[O:15][P:16](=[O:17])([OH:18])[O:19][CH2:20][C@H:21]3[O:22][C@@H:23]([n:24]4[cH:25][n:26][c:27]5[c:28]([NH2:29])[n:30][cH:31][n:32][c:33]45)[C@H:34]([OH:35])[C@@H:36]3[OH:37])[C@@H:38]([OH:39])[C@H:40]2[OH:41])[CH:42]=[CH:43][CH2:44]1.[O:45]=[CH:46][C@@H:47]([OH:48])[C@@H:49]([OH:50])[CH2:51][C:52](=[O:53])[C:54](=[O:55])[OH:56]\u003e\u003e[NH2:1][C:2](=[O:3])[c:4]1[cH:5][n+:6]([C@@H:7]2[O:8][C@H:9]([CH2:10][O:11][P:12](=[O:13])([OH:14])[O:15][P:16](=[O:17])([OH:18])[O:19][CH2:20][C@H:21]3[O:22][C@@H:23]([n:24]4[cH:25][n:26][c:27]5[c:28]([NH2:29])[n:30][cH:31][n:32][c:33]45)[C@H:34]([OH:35])[C@@H:36]3[OH:37])[C@@H:38]([OH:39])[C@H:40]2[OH:41])[cH:42][cH:43][cH:44]1.[OH:45][CH2:46][C@@H:47]([OH:48])[C@@H:49]([OH:50])[CH2:51][C:52](=[O:53])[C:54](=[O:55])[OH:56]",
              "count": 1
            },
            {
              "value": "[NH2:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([C@@H:9]2[O:10][C@H:11]([CH2:12][O:13][P:14](=[O:15])([OH:16])[O:17][P:18](=[O:19])([OH:20])[O:21][CH2:22][C@H:23]3[O:24][C@@H:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[C@H:36]([OH:37])[C@@H:38]3[OH:39])[C@@H:40]([OH:41])[C@H:42]2[OH:43])[cH:44]1.[OH:45][CH2:46][CH2:47][c:48]1[cH:49][cH:50][cH:51][cH:52][cH:53]1\u003e\u003e[H+].[NH2:1][C:2](=[O:3])[C:4]1=[CH:44][N:8]([C@@H:9]2[O:10][C@H:11]([CH2:12][O:13][P:14](=[O:15])([OH:16])[O:17][P:18](=[O:19])([OH:20])[O:21][CH2:22][C@H:23]3[O:24][C@@H:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[C@H:36]([OH:37])[C@@H:38]3[OH:39])[C@@H:40]([OH:41])[C@H:42]2[OH:43])[CH:7]=[CH:6][CH2:5]1.[O:45]=[CH:46][CH2:47][c:48]1[cH:49][cH:50][cH:51][cH:52][cH:53]1",
              "count": 1
            },
            {
              "value": "[H+].[NH2:1][C:2](=[O:3])[C:4]1=[CH:5][N:6]([C@@H:7]2[O:8][C@H:9]([CH2:10][O:11][P:12](=[O:13])([OH:14])[O:15][P:16](=[O:17])([OH:18])[O:19][CH2:20][C@H:21]3[O:22][C@@H:23]([n:24]4[cH:25][n:26][c:27]5[c:28]([NH2:29])[n:30][cH:31][n:32][c:33]45)[C@H:34]([OH:35])[C@@H:36]3[OH:37])[C@@H:38]([OH:39])[C@H:40]2[OH:41])[CH:42]=[CH:43][CH2:44]1.[O:45]=[CH:46][CH2:47][c:48]1[cH:49][cH:50][cH:51][cH:52][cH:53]1\u003e\u003e[NH2:1][C:2](=[O:3])[c:4]1[cH:5][n+:6]([C@@H:7]2[O:8][C@H:9]([CH2:10][O:11][P:12](=[O:13])([OH:14])[O:15][P:16](=[O:17])([OH:18])[O:19][CH2:20][C@H:21]3[O:22][C@@H:23]([n:24]4[cH:25][n:26][c:27]5[c:28]([NH2:29])[n:30][cH:31][n:32][c:33]45)[C@H:34]([OH:35])[C@@H:36]3[OH:37])[C@@H:38]([OH:39])[C@H:40]2[OH:41])[cH:42][cH:43][cH:44]1.[OH:45][CH2:46][CH2:47][c:48]1[cH:49][cH:50][cH:51][cH:52][cH:53]1",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CC=O.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.[H+]\u003e\u003eCCO.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1",
      "depiction": "_static/catalog-reactions/aam-enzyme_map.svg"
    },
    {
      "id": "aam/flower_c",
      "task": "aam",
      "name": "flower_c",
      "title": "FlowER composite atom mappings",
      "description": "Unique multi-step test-set mappings retaining only reacting explicit hydrogens; inputs are canonical unmapped SMILES with removable hydrogens made implicit.",
      "benchmark_role": "Evaluate atom mapping on overall transformations spanning at least two elementary transitions.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "joung2025electron",
        "fong2026flower_data"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 38745,
      "size": 6116189,
      "sha256": "75f34235813ce9accff59134536f6e1f0f6af5c9a16a381e7a75e96b0f52d203",
      "columns": [
        "r_id",
        "ground_truth",
        "rxn",
        "original_id",
        "n_steps"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "n_steps": {
          "role": "summary",
          "description": "Minimum number of elementary transitions connecting the composite reaction states.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "ground_truth": "[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[Br:7].[CH3:8][N:9]1[C:10](=[O:11])[N:12]([H:32])[C:13](=[O:14])[C:15]1=[O:16].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH:18…",
          "rxn": "CCO.CCOC(=O)CBr.CN1C(=O)NC(=O)C1=O.[K+].[OH-]\u003e\u003eCCO.CCOC(=O)CN1C(=O)C(=O)N(C)C1=O.O.[Br-].[K+]",
          "original_id": "1:p1",
          "n_steps": "2"
        },
        {
          "r_id": "1",
          "ground_truth": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[O-:27][H:48].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[O-:27].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:…",
          "rxn": "CC(=O)Nc1nc(C)c(-c2ccc(S(C)(=O)=O)c(-n3ccnc3)c2)s1.CCO.Cl.[Na+].[OH-]\u003e\u003eCC(=O)[O-].CCO.Cc1nc(N)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]",
          "original_id": "2:p1",
          "n_steps": "3"
        },
        {
          "r_id": "2",
          "ground_truth": "[CH2:28]([O:29][H:51])[CH3:30].[ClH:31].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([O-:29])[CH3:30].[ClH:31].[Na+:26].[n:…",
          "rxn": "CC(=O)Nc1nc(C)c(-c2ccc(S(C)(=O)=O)c(-n3ccnc3)c2)s1.CCO.Cl.[Na+].[OH-]\u003e\u003eCC(=O)O.CC[O-].Cc1nc(N)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]",
          "original_id": "2:p2",
          "n_steps": "3"
        },
        {
          "r_id": "3",
          "ground_truth": "[CH2:28]([OH:29])[CH3:30].[Cl:31][H:55].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl-:31].[Na+:26].[n:…",
          "rxn": "CC(=O)Nc1nc(C)c(-c2ccc(S(C)(=O)=O)c(-n3ccnc3)c2)s1.CCO.Cl.[Na+].[OH-]\u003e\u003eCC(=O)O.CCO.Cc1nc(N)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.[Cl-].[Na+]",
          "original_id": "2:p3",
          "n_steps": "3"
        },
        {
          "r_id": "4",
          "ground_truth": "[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[Br:12].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14].[O:15]([c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27])[H:40]\u003e\u003e[Br-:12].[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH…",
          "rxn": "BrCc1ccccc1.CN(C)C=O.O=C([O-])[O-].O=Cc1ccc(C(F)(F)F)cc1O.[K+].[K+]\u003e\u003eC[NH+](C)C=O.O=C([O-])[O-].O=Cc1ccc(C(F)(F)F)cc1OCc1ccccc1.[Br-].[K+].[K+]",
          "original_id": "3:p1",
          "n_steps": "2"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0,
        "n_steps": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 38745,
          "unique": 38745,
          "top": [
            {
              "value": "[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[Br:7].[CH3:8][N:9]1[C:10](=[O:11])[N:12]([H:32])[C:13](=[O:14])[C:15]1=[O:16].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH:18][H:32]",
              "count": 1
            },
            {
              "value": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[O-:27][H:48].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[O-:27].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:48])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[CH2:28]([O:29][H:51])[CH3:30].[ClH:31].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([O-:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:51])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[CH2:28]([OH:29])[CH3:30].[Cl:31][H:55].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl-:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:55])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[Br:12].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14].[O:15]([c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27])[H:40]\u003e\u003e[Br-:12].[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[O:15][c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27].[CH3:28][N+:29]([CH:30]=[O:31])([CH3:32])[H:40].[K+:13].[K+:14]",
              "count": 1
            },
            {
              "value": "[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[Br:12].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14].[O:15]([c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27])[H:40]\u003e\u003e[Br-:12].[C:1](=[O:2])([O:3][H:40])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[O:15][c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14]",
              "count": 1
            },
            {
              "value": "[Li+:1].[O:20]1[CH2:21][CH2:22][O:23][CH2:24][CH2:25]1.[O:2]([C:3](=[O:4])[CH:5]([O:6][c:7]1[cH:8][cH:9][cH:10][c:11](-[n:12]2[cH:13][n:14][n:15][n:16]2)[cH:17]1)[CH3:18])[CH3:19].[OH-:26]\u003e\u003e[C:3](=[O:4])([CH:5]([O:6][c:7]1[cH:8][cH:9][cH:10][c:11](-[n:12]2[cH:13][n:14][n:15][n:16]2)[cH:17]1)[CH3:18])[OH:26].[Li+:1].[O-:2][CH3:19].[O:20]1[CH2:21][CH2:22][O:23][CH2:24][CH2:25]1",
              "count": 1
            },
            {
              "value": "[CH2:1]([N:2]([CH2:3][CH3:4])[CH2:5][CH3:6])[CH3:7].[CH2:8]([C:9]([O:10][CH2:11][CH3:12])=[O:13])[Br:14].[CH:15]1([NH:16][H:50])[CH2:17][CH2:18][CH2:19][CH2:20]1.[O:21]1[CH2:22][CH2:23][CH2:24][CH2:25]1\u003e\u003e[Br-:14].[CH2:1]([N+:2]([CH2:3][CH3:4])([CH2:5][CH3:6])[H:50])[CH3:7].[CH2:8]([C:9]([O:10][CH2:11][CH3:12])=[O:13])[NH:16][CH:15]1[CH2:17][CH2:18][CH2:19][CH2:20]1.[O:21]1[CH2:22][CH2:23][CH2:24][CH2:25]1",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CCO.CCOC(=O)CBr.CN1C(=O)NC(=O)C1=O.[K+].[OH-]\u003e\u003eCCO.CCOC(=O)CN1C(=O)C(=O)N(C)C1=O.O.[Br-].[K+]",
      "depiction": "_static/catalog-reactions/aam-flower_c.svg"
    },
    {
      "id": "aam/flower_e",
      "task": "aam",
      "name": "flower_e",
      "title": "FlowER elementary atom mappings",
      "description": "Unique elementary test-set mappings retaining only reacting explicit hydrogens; inputs are canonical unmapped SMILES with removable hydrogens made implicit.",
      "benchmark_role": "Evaluate atom mapping on conserved mechanistic elementary steps from the corrected May-2026 FlowER test split.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "joung2025electron",
        "fong2026flower_data"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 179345,
      "size": 12842463,
      "sha256": "696f0a08fa7872309918c0bc1de7cfe3a32ba862e4d732775e12844894159d8d",
      "columns": [
        "r_id",
        "ground_truth",
        "rxn",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "ground_truth": "[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[Br:7].[CH3:8][N:9]1[C:10](=[O:11])[NH:12][C:13](=[O:14])[C:15]1=[O:16].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[NH+:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH-:18]",
          "rxn": "CCO.CCOC(=O)CBr.CN1C(=O)NC(=O)C1=O.[K+].[OH-]\u003e\u003eCCO.CCOC(=O)C[NH+]1C(=O)C(=O)N(C)C1=O.[Br-].[K+].[OH-]",
          "original_id": "1:1"
        },
        {
          "r_id": "1",
          "ground_truth": "[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N+:12]1([H:32])[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[O…",
          "rxn": "CCO.CCOC(=O)C[NH+]1C(=O)C(=O)N(C)C1=O.[Br-].[K+].[OH-]\u003e\u003eCCO.CCOC(=O)CN1C(=O)C(=O)N(C)C1=O.O.[Br-].[K+]",
          "original_id": "1:2"
        },
        {
          "r_id": "2",
          "ground_truth": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([C…",
          "rxn": "CC(=O)Nc1nc(C)c(-c2ccc(S(C)(=O)=O)c(-n3ccnc3)c2)s1.CCO.Cl.[Na+].[OH-]\u003e\u003eCCO.Cc1nc(NC(C)([O-])O)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]",
          "original_id": "2:1"
        },
        {
          "r_id": "3",
          "ground_truth": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11]([O-:12])([CH3:13])[OH:27])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-…",
          "rxn": "CCO.Cc1nc(NC(C)([O-])O)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]\u003e\u003eCC(=O)O.CCO.Cc1nc([NH-])sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]",
          "original_id": "2:2"
        },
        {
          "r_id": "4",
          "ground_truth": "[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl:31][H:55].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH-:10])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl-:31].[Na+:26].[…",
          "rxn": "CC(=O)O.CCO.Cc1nc([NH-])sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.Cl.[Na+]\u003e\u003eCC(=O)O.CCO.Cc1nc(N)sc1-c1ccc(S(C)(=O)=O)c(-n2ccnc2)c1.[Cl-].[Na+]",
          "original_id": "2:3"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 179345,
          "unique": 179345,
          "top": [
            {
              "value": "[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[Br:7].[CH3:8][N:9]1[C:10](=[O:11])[NH:12][C:13](=[O:14])[C:15]1=[O:16].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[NH+:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH-:18]",
              "count": 1
            },
            {
              "value": "[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N+:12]1([H:32])[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH-:18]\u003e\u003e[Br-:7].[CH2:19]([OH:20])[CH3:21].[CH2:1]([C:2]([O:3][CH2:4][CH3:5])=[O:6])[N:12]1[C:10](=[O:11])[N:9]([CH3:8])[C:15](=[O:16])[C:13]1=[O:14].[K+:17].[OH:18][H:32]",
              "count": 1
            },
            {
              "value": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[OH-:27].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11](=[O:12])[CH3:13])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11]([O-:12])([CH3:13])[OH:27])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][C:11]([O-:12])([CH3:13])[OH:27])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH-:10])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl:31][H:55].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH-:10])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([OH:29])[CH3:30].[Cl-:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:55])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[C:11](=[O:12])([CH3:13])[O:27][H:48].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH-:10])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[O-:27].[CH2:28]([OH:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:48])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([O:29][H:51])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH-:10])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1\u003e\u003e[C:11](=[O:12])([CH3:13])[OH:27].[CH2:28]([O-:29])[CH3:30].[ClH:31].[Na+:26].[n:1]1(-[c:2]2[cH:3][c:4](-[c:5]3[c:6]([CH3:7])[n:8][c:9]([NH:10][H:51])[s:14]3)[cH:15][cH:16][c:17]2[S:18]([CH3:19])(=[O:20])=[O:21])[cH:22][cH:23][n:24][cH:25]1",
              "count": 1
            },
            {
              "value": "[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[Br:12].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14].[OH:15][c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27]\u003e\u003e[Br-:12].[C:1](=[O:2])([O-:3])[O-:4].[CH2:5]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[OH+:15][c:16]1[cH:17][c:18]([C:19]([F:20])([F:21])[F:22])[cH:23][cH:24][c:25]1[CH:26]=[O:27].[CH3:28][N:29]([CH:30]=[O:31])[CH3:32].[K+:13].[K+:14]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CCO.CCOC(=O)CBr.CN1C(=O)NC(=O)C1=O.[K+].[OH-]\u003e\u003eCCO.CCOC(=O)C[NH+]1C(=O)C(=O)N(C)C1=O.[Br-].[K+].[OH-]",
      "depiction": "_static/catalog-reactions/aam-flower_e.svg"
    },
    {
      "id": "aam/golden",
      "task": "aam",
      "name": "golden",
      "title": "Golden atom-mapping set",
      "description": "Curated synthetic-chemistry atom-mapping benchmark.",
      "benchmark_role": "Compare mapper outputs with a curated synthetic reference set.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "chen2024precise",
        "lin2022atom"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 1758,
      "size": 528456,
      "sha256": "ccce1ab8a18a45559cdbf87bcd3ecd838fc6e1cd1e3ad8d5815e39af5ddd49d9",
      "columns": [
        "r_id",
        "reactions",
        "ground_truth",
        "rxn_mapper",
        "graphormer",
        "local_mapper",
        "rdt",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactions": {
          "role": "reaction",
          "description": "Reaction SMILES string retained under the upstream plural field name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by RXNMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "graphormer": {
          "role": "prediction",
          "description": "Mapping predicted by Graphormer.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "local_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by LocalMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rdt": {
          "role": "prediction",
          "description": "Mapping predicted by RDT.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "golden_1",
          "reactions": "C=CCC(N)(c1ccccc1)c1ccccc1.O=CC(C(=O)N1CCOCC1)c1ccccc1\u003e\u003eC=CCC(N=C(c1ccccc1)c1ccccc1)C(C(=O)N1CCOCC1)c1ccccc1",
          "ground_truth": "[NH2:1][C:2]([CH2:3][CH:4]=[CH2:5])([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1.[O:18]=[CH:19][CH:20]([C:21](=[O:22])[N:23]1[CH2:24][CH2:25][O:26][CH2:27][CH2:28]1)[c:29]1[cH:30][cH:31][cH:32][cH:33][cH:34]1\u003e\u003e[N:1](=[C:2]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[c:12]1[cH:13][cH…",
          "rxn_mapper": "[CH2:1]=[CH:2][CH2:3][C:6]([NH2:5])([c:7]1[cH:8][cH:9][cH:10][cH:11][cH:12]1)[c:13]1[cH:14][cH:15][cH:16][cH:17][cH:18]1.O=[CH:4][CH:19]([C:20](=[O:21])[N:22]1[CH2:23][CH2:24][O:25][CH2:26][CH2:27]1)[c:28]1[cH:29][cH:30][cH:31][cH:32][cH:33]1\u003e\u003e[CH2:1]=[CH:2][CH2:3][CH:4]([N:5]=[C:6]([c:7]1[cH:8][cH:9][cH:10][cH:11][cH…",
          "graphormer": "[CH2:25]1[CH2:24][N:23]([CH2:28][CH2:27][O:26]1)[C:21](=[O:22])[CH:20]([CH:19]=[O:18])[c:29]1[cH:34][cH:33][cH:32][cH:31][cH:30]1.[cH:8]1[cH:7][c:6]([cH:11][cH:10][cH:9]1)[C:4]([c:12]1[cH:17][cH:16][cH:15][cH:14][cH:13]1)([NH2:5])[CH2:3][CH:2]=[CH2:1]\u003e\u003e[cH:8]1[cH:7][c:6]([cH:11][cH:10][cH:9]1)[C:4]([c:12]1[cH:17][cH:1…",
          "local_mapper": "[CH2:1]=[CH:2][CH2:3][C:6]([NH2:5])([c:7]1[cH:8][cH:9][cH:10][cH:11][cH:12]1)[c:13]1[cH:14][cH:15][cH:16][cH:17][cH:18]1.O=[CH:4][CH:19]([C:20](=[O:21])[N:22]1[CH2:23][CH2:24][O:25][CH2:26][CH2:27]1)[c:28]1[cH:29][cH:30][cH:31][cH:32][cH:33]1\u003e\u003e[CH2:1]=[CH:2][CH2:3][CH:4]([N:5]=[C:6]([c:7]1[cH:8][cH:9][cH:10][cH:11][cH…",
          "rdt": "[O:34]=[CH:1][CH:2]([c:3]1[cH:4][cH:5][cH:6][cH:7][cH:8]1)[C:9](=[O:10])[N:11]2[CH2:12][CH2:13][O:14][CH2:15][CH2:16]2.[CH2:17]=[CH:18][CH2:19][C:20]([NH2:21])([c:22]1[cH:23][cH:24][cH:25][cH:26][cH:27]1)[c:28]2[cH:29][cH:30][cH:31][cH:32][cH:33]2\u003e\u003e[c:3]1([CH:2]([CH:1]([CH2:19][CH:18]=[CH2:17])[N:21]=[C:20]([c:28]2[cH…",
          "original_id": "golden_0"
        },
        {
          "r_id": "golden_2",
          "reactions": "C=CC(O)C(C)N.C=CCSCC(C)=O\u003e\u003eCC(=O)CSCC=CC(O)C(C)N",
          "ground_truth": "[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH2:8].[CH3:9][CH:10]([NH2:11])[CH:12]([OH:13])[CH:14]=[CH2:15]\u003e\u003e[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH:14][CH:12]([CH:10]([CH3:9])[NH2:11])[OH:13]",
          "rxn_mapper": "C=[CH:8][CH:9]([OH:10])[CH:11]([CH3:12])[NH2:13].C=[CH:7][CH2:6][S:5][CH2:4][C:2]([CH3:1])=[O:3]\u003e\u003e[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH:8][CH:9]([OH:10])[CH:11]([CH3:12])[NH2:13]",
          "graphormer": "[CH3:14][C:13](=[O:15])[CH2:12][S:11][CH2:10][CH:9]=[CH2:8].[NH2:7][CH:5]([CH3:6])[CH:3]([OH:4])[CH:2]=[CH2:1]\u003e\u003e[CH:2](=[CH:9][CH2:10][S:11][CH2:12][C:13]([CH3:14])=[O:15])[CH:3]([OH:4])[CH:5]([NH2:7])[CH3:6]",
          "local_mapper": "C=[CH:8][CH:9]([OH:10])[CH:11]([CH3:12])[NH2:13].C=[CH:7][CH2:6][S:5][CH2:4][C:2]([CH3:1])=[O:3]\u003e\u003e[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH:8][CH:9]([OH:10])[CH:11]([CH3:12])[NH2:13]",
          "rdt": "[O:1]=[C:2]([CH3:3])[CH2:4][S:5][CH2:6][CH:14]=[CH2:15].[OH:7][CH:8]([CH:9]=[CH2:10])[CH:11]([NH2:12])[CH3:13]\u003e\u003e[O:1]=[C:2]([CH3:3])[CH2:4][S:5][CH2:6][CH:10]=[CH:9][CH:8]([OH:7])[CH:11]([NH2:12])[CH3:13]",
          "original_id": "golden_1"
        },
        {
          "r_id": "golden_3",
          "reactions": "C=CCC(CCC(COCc1ccccc1)O[Si](C)(C)C(C)(C)C)OS(C)(=O)=O\u003e\u003eC=CCC1CCC(COCc2ccccc2)O1",
          "ground_truth": "[CH3:1][C:2]([CH3:3])([CH3:4])[Si:5]([CH3:6])([CH3:7])[O:8][CH:9]([CH2:10][CH2:11][CH:12]([CH2:13][CH:14]=[CH2:15])[O:16][S:17]([CH3:18])(=[O:19])=[O:20])[CH2:21][O:22][CH2:23][c:24]1[cH:25][cH:26][cH:27][cH:28][cH:29]1\u003e\u003e[O:8]1[CH:9]([CH2:21][O:22][CH2:23][c:24]2[cH:25][cH:26][cH:27][cH:28][cH:29]2)[CH2:10][CH2:11][CH…",
          "rxn_mapper": "[CH2:1]=[CH:2][CH2:3][CH:4]([CH2:5][CH2:6][CH:7]([CH2:8][O:9][CH2:10][c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1)O[Si](C)(C)C(C)(C)C)[O:17]S(C)(=O)=O\u003e\u003e[CH2:1]=[CH:2][CH2:3][CH:4]1[CH2:5][CH2:6][CH:7]([CH2:8][O:9][CH2:10][c:11]2[cH:12][cH:13][cH:14][cH:15][cH:16]2)[O:17]1",
          "graphormer": "[CH3:22][C:21]([CH3:24])([CH3:23])[Si:18]([CH3:19])([CH3:20])[O:17][CH:7]([CH2:6][CH2:5][CH:4]([CH2:3][CH:2]=[CH2:1])[O:25][S:26](=[O:28])(=[O:29])[CH3:27])[CH2:8][O:9][CH2:10][c:11]1[cH:16][cH:15][cH:14][cH:13][cH:12]1\u003e\u003e[cH:13]1[cH:12][c:11]([cH:16][cH:15][cH:14]1)[CH2:10][O:9][CH2:8][CH:7]1[O:17][CH:4]([CH2:5][CH2:6…",
          "local_mapper": "[CH2:1]=[CH:2][CH2:3][CH:4]([CH2:5][CH2:6][CH:7]([CH2:8][O:9][CH2:10][c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1)[O:17][Si](C)(C)C(C)(C)C)OS(C)(=O)=O\u003e\u003e[CH2:1]=[CH:2][CH2:3][CH:4]1[CH2:5][CH2:6][CH:7]([CH2:8][O:9][CH2:10][c:11]2[cH:12][cH:13][cH:14][cH:15][cH:16]2)[O:17]1",
          "rdt": "[O:18]=[S:19](=[O:20])([O:1][CH:2]([CH2:3][CH:4]=[CH2:5])[CH2:6][CH2:7][CH:8]([O:21][Si:22]([CH3:23])([CH3:24])[C:25]([CH3:26])([CH3:27])[CH3:28])[CH2:9][O:10][CH2:11][c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1)[CH3:29]\u003e\u003e[CH:8]1([O:1][CH:2]([CH2:3][CH:4]=[CH2:5])[CH2:6][CH2:7]1)[CH2:9][O:10][CH2:11][c:12]2[cH:17][cH:1…",
          "original_id": "golden_2"
        },
        {
          "r_id": "golden_4",
          "reactions": "CCOC(=O)CC(=O)OCC.O=[N+]([O-])C=Cc1ccc(Cl)cc1\u003e\u003eCCOC(=O)C(C(=O)OCC)C(C[N+](=O)[O-])c1ccc(Cl)cc1",
          "ground_truth": "[CH3:13][CH2:14][O:15][C:16](=[O:17])[CH2:18][C:19](=[O:20])[O:21][CH2:22][CH3:23].[Cl:1][c:2]1[cH:3][cH:4][c:5]([CH:6]=[CH:7][N+:8]([O-:9])=[O:10])[cH:11][cH:12]1\u003e\u003e[Cl:1][c:2]1[cH:3][cH:4][c:5]([CH:6]([CH2:7][N+:8]([O-:9])=[O:10])[CH:18]([C:16]([O:15][CH2:14][CH3:13])=[O:17])[C:19](=[O:20])[O:21][CH2:22][CH3:23])[cH:…",
          "rxn_mapper": "[CH3:1][CH2:2][O:3][C:4](=[O:5])[CH2:6][C:7](=[O:8])[O:9][CH2:10][CH3:11].[O:15]=[N+:14]([O-:16])[CH:13]=[CH:12][c:17]1[cH:18][cH:19][c:20]([Cl:21])[cH:22][cH:23]1\u003e\u003e[CH3:1][CH2:2][O:3][C:4](=[O:5])[CH:6]([C:7](=[O:8])[O:9][CH2:10][CH3:11])[CH:12]([CH2:13][N+:14](=[O:15])[O-:16])[c:17]1[cH:18][cH:19][c:20]([Cl:21])[cH:…",
          "graphormer": "[CH3:1][CH2:2][O:3][C:4](=[O:5])[CH2:6][C:7](=[O:8])[O:9][CH2:10][CH3:11].[cH:19]1[cH:18][c:17]([cH:23][cH:22][c:20]1[Cl:21])[CH:16]=[CH:15][N+:13](=[O:12])[O-:14]\u003e\u003e[C:4](=[O:5])([O:3][CH2:2][CH3:1])[CH:6]([C:7](=[O:8])[O:9][CH2:10][CH3:11])[CH:16]([CH2:15][N+:13](=[O:12])[O-:14])[c:17]1[cH:18][cH:19][c:20]([cH:22][cH…",
          "local_mapper": "[CH3:11][CH2:10][O:9][C:7](=[O:8])[CH2:6][C:4](=[O:5])[O:3][CH2:2][CH3:1].[O:15]=[N+:14]([O-:16])[CH:13]=[CH:12][c:17]1[cH:18][cH:19][c:20]([Cl:21])[cH:22][cH:23]1\u003e\u003e[CH3:1][CH2:2][O:3][C:4](=[O:5])[CH:6]([C:7](=[O:8])[O:9][CH2:10][CH3:11])[CH:12]([CH2:13][N+:14](=[O:15])[O-:16])[c:17]1[cH:18][cH:19][c:20]([Cl:21])[cH:…",
          "rdt": "[O:1]=[N+:2]([O-:3])[CH:4]=[CH:5][c:6]1[cH:7][cH:8][c:9]([Cl:10])[cH:11][cH:12]1.[O:13]=[C:14]([O:15][CH2:16][CH3:17])[CH2:18][C:19](=[O:20])[O:21][CH2:22][CH3:23]\u003e\u003e[CH2:4]([N+:2](=[O:1])[O-:3])[CH:5]([c:6]1[cH:12][cH:11][c:9]([cH:8][cH:7]1)[Cl:10])[CH:18]([C:14](=[O:13])[O:15][CH2:16][CH3:17])[C:19](=[O:20])[O:21][CH…",
          "original_id": "golden_3"
        },
        {
          "r_id": "golden_5",
          "reactions": "CN(CC#Cc1ccsc1)c1ccccc1.O\u003e\u003eCN(C(=CC=O)c1ccsc1)c1ccccc1",
          "ground_truth": "[CH3:1][N:2]([CH2:3][C:4]#[C:5][c:6]1[cH:7][cH:8][s:9][cH:10]1)[c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1.[OH2:17]\u003e\u003e[CH3:1][N:2]([C:5](=[CH:4][CH:3]=[O:17])[c:6]1[cH:7][cH:8][s:9][cH:10]1)[c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1",
          "rxn_mapper": "[CH3:1][N:2]([CH2:3][C:4]#[C:5][c:7]1[cH:8][cH:9][s:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1.[OH2:6]\u003e\u003e[CH3:1][N:2]([C:3](=[CH:4][CH:5]=[O:6])[c:7]1[cH:8][cH:9][s:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1",
          "graphormer": "[OH2:17].[cH:12]1[cH:13][cH:14][cH:15][cH:16][c:11]1[N:2]([CH3:1])[CH2:3][C:4]#[C:5][c:6]1[cH:10][s:9][cH:8][cH:7]1\u003e\u003e[cH:12]1[cH:13][cH:14][cH:15][cH:16][c:11]1[N:2]([CH3:1])[C:5](=[CH:4][CH:3]=[O:17])[c:6]1[cH:10][s:9][cH:8][cH:7]1",
          "local_mapper": "[CH3:1][N:2]([CH2:5][C:4]#[C:3][c:7]1[cH:8][cH:9][s:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1.[OH2:6]\u003e\u003e[CH3:1][N:2]([C:3](=[CH:4][CH:5]=[O:6])[c:7]1[cH:8][cH:9][s:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1",
          "rdt": "[C:1](#[C:2][CH2:3][N:4]([c:5]1[cH:6][cH:7][cH:8][cH:9][cH:10]1)[CH3:11])[c:12]2[cH:13][s:14][cH:15][cH:16]2.[OH2:17]\u003e\u003e[CH3:11][N:4]([C:3](=[CH:2][CH:1]=[O:17])[c:12]1[cH:13][s:14][cH:15][cH:16]1)[c:5]2[cH:6][cH:7][cH:8][cH:9][cH:10]2",
          "original_id": "golden_4"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "reactions": 0,
        "ground_truth": 0,
        "rxn_mapper": 0,
        "graphormer": 0,
        "local_mapper": 0,
        "rdt": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 1758,
          "unique": 1758,
          "top": [
            {
              "value": "[NH2:1][C:2]([CH2:3][CH:4]=[CH2:5])([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1.[O:18]=[CH:19][CH:20]([C:21](=[O:22])[N:23]1[CH2:24][CH2:25][O:26][CH2:27][CH2:28]1)[c:29]1[cH:30][cH:31][cH:32][cH:33][cH:34]1\u003e\u003e[N:1](=[C:2]([c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1)[c:12]1[cH:13][cH:14][cH:15][cH:16][cH:17]1)[CH:19]([CH2:5][CH:4]=[CH2:3])[CH:20]([C:21](=[O:22])[N:23]1[CH2:24][CH2:25][O:26][CH2:27][CH2:28]1)[c:29]1[cH:30][cH:31][cH:32][cH:33][cH:34]1",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH2:8].[CH3:9][CH:10]([NH2:11])[CH:12]([OH:13])[CH:14]=[CH2:15]\u003e\u003e[CH3:1][C:2](=[O:3])[CH2:4][S:5][CH2:6][CH:7]=[CH:14][CH:12]([CH:10]([CH3:9])[NH2:11])[OH:13]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([CH3:3])([CH3:4])[Si:5]([CH3:6])([CH3:7])[O:8][CH:9]([CH2:10][CH2:11][CH:12]([CH2:13][CH:14]=[CH2:15])[O:16][S:17]([CH3:18])(=[O:19])=[O:20])[CH2:21][O:22][CH2:23][c:24]1[cH:25][cH:26][cH:27][cH:28][cH:29]1\u003e\u003e[O:8]1[CH:9]([CH2:21][O:22][CH2:23][c:24]2[cH:25][cH:26][cH:27][cH:28][cH:29]2)[CH2:10][CH2:11][CH:12]1[CH2:13][CH:14]=[CH2:15]",
              "count": 1
            },
            {
              "value": "[CH3:13][CH2:14][O:15][C:16](=[O:17])[CH2:18][C:19](=[O:20])[O:21][CH2:22][CH3:23].[Cl:1][c:2]1[cH:3][cH:4][c:5]([CH:6]=[CH:7][N+:8]([O-:9])=[O:10])[cH:11][cH:12]1\u003e\u003e[Cl:1][c:2]1[cH:3][cH:4][c:5]([CH:6]([CH2:7][N+:8]([O-:9])=[O:10])[CH:18]([C:16]([O:15][CH2:14][CH3:13])=[O:17])[C:19](=[O:20])[O:21][CH2:22][CH3:23])[cH:11][cH:12]1",
              "count": 1
            },
            {
              "value": "[CH3:1][N:2]([CH2:3][C:4]#[C:5][c:6]1[cH:7][cH:8][s:9][cH:10]1)[c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1.[OH2:17]\u003e\u003e[CH3:1][N:2]([C:5](=[CH:4][CH:3]=[O:17])[c:6]1[cH:7][cH:8][s:9][cH:10]1)[c:11]1[cH:12][cH:13][cH:14][cH:15][cH:16]1",
              "count": 1
            },
            {
              "value": "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][cH:7][c:8]([CH:9]=[C:10]2[CH2:11][CH2:12]2)[cH:13][cH:14]1\u003e\u003e[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][cH:7][c:8]([C:9]2=[CH:12][CH2:11][CH2:10]2)[cH:13][cH:14]1",
              "count": 1
            },
            {
              "value": "[O:1]=[N+:2]([O-:3])[c:4]1[cH:5][cH:6][cH:7][cH:8][c:9]1[N:10]=[N+:11]=[N-:12]\u003e\u003e[O-:1][n+:2]1[o:3][n:10][c:9]2[c:4]1[cH:5][cH:6][cH:7][cH:8]2",
              "count": 1
            },
            {
              "value": "[CH3:1][OH:2].[CH3:3][CH:4]([O:5][C:6]([NH2:7])=[O:8])[CH:9]=[CH:10][c:11]1[cH:12][cH:13][c:14]([Br:15])[cH:16][cH:17]1\u003e\u003e[CH3:1][O:2][C:6]([NH:7][CH:10]([CH:9]=[CH:4][CH3:3])[c:11]1[cH:12][cH:13][c:14]([Br:15])[cH:16][cH:17]1)=[O:8]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "reactions",
      "reaction_text": "C=CCC(N)(c1ccccc1)c1ccccc1.O=CC(C(=O)N1CCOCC1)c1ccccc1\u003e\u003eC=CCC(N=C(c1ccccc1)c1ccccc1)C(C(=O)N1CCOCC1)c1ccccc1",
      "depiction": "_static/catalog-reactions/aam-golden.svg"
    },
    {
      "id": "aam/natcomm",
      "task": "aam",
      "name": "natcomm",
      "title": "Nature Communications atom mapping",
      "description": "Literature-derived reference atom-mapping set.",
      "benchmark_role": "Compare mapping methods on literature-derived reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "jaworski2019automatic"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 491,
      "size": 132874,
      "sha256": "c62f4084990533d36bd9ba706cd78a80de0bad14ee139cdf1fb3c00422da2343",
      "columns": [
        "r_id",
        "reactions",
        "ground_truth",
        "rxn_mapper",
        "graphormer",
        "local_mapper",
        "rdt",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactions": {
          "role": "reaction",
          "description": "Reaction SMILES string retained under the upstream plural field name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by RXNMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "graphormer": {
          "role": "prediction",
          "description": "Mapping predicted by Graphormer.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "local_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by LocalMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rdt": {
          "role": "prediction",
          "description": "Mapping predicted by RDT.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "natcomm_1",
          "reactions": "CC1CCCN1CCc1ccc2cc(C(O)c3cccc(F)c3)ccc2c1\u003e\u003eCC1CCCN1CCc1ccc2cc(C(=O)c3cccc(F)c3)ccc2c1",
          "ground_truth": "[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([CH:19]([OH:20])[c:21]3[cH:22][cH:23][cH:24][c:25]([F:26])[cH:27]3)[cH:15][cH:16][c:17]2[cH:18]1\u003e\u003e[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([C:19](=[O:20])[c:21]3[cH:22]…",
          "rxn_mapper": "[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([CH:15]([OH:16])[c:17]3[cH:18][cH:19][cH:20][c:21]([F:22])[cH:23]3)[cH:24][cH:25][c:26]2[cH:27]1\u003e\u003e[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([C:15](=[O:16])[c:17]3[cH:18]…",
          "graphormer": "[CH:15]([OH:16])([c:17]1[cH:18][cH:19][cH:20][c:21]([cH:23]1)[F:22])[c:14]1[cH:24][cH:25][c:26]2[cH:27][c:9]([cH:10][cH:11][c:12]2[cH:13]1)[CH2:8][CH2:7][N:6]1[CH2:5][CH2:4][CH2:3][CH:2]1[CH3:1]\u003e\u003e[c:17]1([cH:18][cH:19][cH:20][c:21]([cH:23]1)[F:22])[C:15](=[O:16])[c:14]1[cH:24][cH:25][c:26]2[cH:27][c:9]([cH:10][cH:11][…",
          "local_mapper": "[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([CH:15]([OH:16])[c:17]3[cH:18][cH:19][cH:20][c:21]([F:22])[cH:23]3)[cH:24][cH:25][c:26]2[cH:27]1\u003e\u003e[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([C:15](=[O:16])[c:17]3[cH:18]…",
          "rdt": "[F:1][c:2]1[cH:3][cH:4][cH:5][c:6]([cH:7]1)[CH:8]([OH:9])[c:10]2[cH:11][cH:12][c:13]3[cH:14][c:15]([cH:16][cH:17][c:18]3[cH:19]2)[CH2:20][CH2:21][N:22]4[CH2:23][CH2:24][CH2:25][CH:26]4[CH3:27]\u003e\u003e[cH:7]1[c:6]([cH:5][cH:4][cH:3][c:2]1[F:1])[C:8](=[O:9])[c:10]2[cH:11][cH:12][c:13]3[cH:14][c:15]([cH:16][cH:17][c:18]3[cH:19…",
          "original_id": "natcomm_0"
        },
        {
          "r_id": "natcomm_2",
          "reactions": "CCOC(=O)C(C)(C)Oc1ccc(C)nc1.O\u003e\u003eCc1ccc(OC(C)(C)C(=O)O)cn1",
          "ground_truth": "[CH3:2][CH2:3][O:4][C:5](=[O:6])[C:7]([CH3:8])([CH3:9])[O:10][c:11]1[cH:12][cH:13][c:14]([CH3:15])[n:16][cH:17]1.[OH2:1]\u003e\u003e[OH:1][C:5](=[O:6])[C:7]([CH3:8])([CH3:9])[O:10][c:11]1[cH:12][cH:13][c:14]([CH3:15])[n:16][cH:17]1",
          "rxn_mapper": "CC[O:12][C:10](=[O:11])[C:7]([CH3:8])([CH3:9])[O:6][c:5]1[cH:4][cH:3][c:2]([CH3:1])[n:14][cH:13]1.O\u003e\u003e[CH3:1][c:2]1[cH:3][cH:4][c:5]([O:6][C:7]([CH3:8])([CH3:9])[C:10](=[O:11])[OH:12])[cH:13][n:14]1",
          "graphormer": "[CH3:7][C:6]([CH3:8])([O:9][c:10]1[cH:16][n:15][c:13]([cH:12][cH:11]1)[CH3:14])[C:4]([O:3][CH2:2][CH3:1])=[O:5].[OH2:17]\u003e\u003e[CH3:7][C:6]([CH3:8])([O:9][c:10]1[cH:16][n:15][c:13]([cH:12][cH:11]1)[CH3:14])[C:4](=[O:5])[OH:17]",
          "local_mapper": "CCO[C:10](=[O:11])[C:7]([CH3:8])([CH3:9])[O:6][c:5]1[cH:4][cH:3][c:2]([CH3:1])[n:14][cH:13]1.[OH2:12]\u003e\u003e[CH3:1][c:2]1[cH:3][cH:4][c:5]([O:6][C:7]([CH3:8])([CH3:9])[C:10](=[O:11])[OH:12])[cH:13][n:14]1",
          "rdt": "[O:1]=[C:2]([O:3][CH2:15][CH3:16])[C:4]([O:5][c:6]1[cH:7][n:8][c:9]([cH:10][cH:11]1)[CH3:12])([CH3:13])[CH3:14].[OH2:17]\u003e\u003e[O:1]=[C:2]([OH:3])[C:4]([O:5][c:6]1[cH:7][n:8][c:9]([cH:10][cH:11]1)[CH3:12])([CH3:13])[CH3:14]",
          "original_id": "natcomm_1"
        },
        {
          "r_id": "natcomm_3",
          "reactions": "COC(=O)c1cc(NS(=O)(=O)c2ccc(C(C)C)cn2)c(Oc2ccccc2OC)c(OCCOC2CCCCO2)c1\u003e\u003eCOC(=O)c1cc(NS(=O)(=O)c2ccc(C(C)C)cn2)c(Oc2ccccc2OC)c(OCCO)c1",
          "ground_truth": "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([CH:18]([CH3:19])[CH3:20])[cH:16][n:17]2)[c:21]([O:22][c:23]2[cH:24][cH:25][cH:26][cH:27][c:28]2[O:29][CH3:30])[c:31]([O:32][CH2:33][CH2:34][O:35][CH:36]2[CH2:37][CH2:38][CH2:39][CH2:40][O:41]2)[cH:42]1\u003e\u003e[CH3:1][O:2][C:…",
          "rxn_mapper": "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([CH:16]([CH3:17])[CH3:18])[cH:19][n:20]2)[c:21]([O:22][c:23]2[cH:24][cH:25][cH:26][cH:27][c:28]2[O:29][CH3:30])[c:31]([O:32][CH2:33][CH2:34][O:35]C2CCCCO2)[cH:36]1\u003e\u003e[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9]…",
          "graphormer": "[O:10]=[S:9](=[O:11])([c:12]1[n:20][cH:19][c:15]([CH:16]([CH3:17])[CH3:18])[cH:14][cH:13]1)[NH:8][c:7]1[c:21]([c:31]([cH:42][c:5]([cH:6]1)[C:3](=[O:4])[O:2][CH3:1])[O:32][CH2:33][CH2:34][O:35][CH:36]1[O:41][CH2:40][CH2:39][CH2:38][CH2:37]1)[O:22][c:23]1[cH:24][cH:25][cH:26][cH:27][c:28]1[O:29][CH3:30]\u003e\u003e[O:10]=[S:9](=[…",
          "local_mapper": "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([CH:16]([CH3:17])[CH3:18])[cH:19][n:20]2)[c:21]([O:22][c:23]2[cH:24][cH:25][cH:26][cH:27][c:28]2[O:29][CH3:30])[c:31]([O:32][CH2:33][CH2:34][O:35]C2CCCCO2)[cH:36]1\u003e\u003e[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9]…",
          "rdt": "[O:1]=[C:2]([O:3][CH3:4])[c:5]1[cH:6][c:7]([O:8][CH2:9][CH2:10][O:11][CH:37]2[O:38][CH2:39][CH2:40][CH2:41][CH2:42]2)[c:12]([O:13][c:14]3[cH:15][cH:16][cH:17][cH:18][c:19]3[O:20][CH3:21])[c:22]([cH:23]1)[NH:24][S:25](=[O:26])(=[O:27])[c:28]4[n:29][cH:30][c:31]([cH:32][cH:33]4)[CH:34]([CH3:35])[CH3:36]\u003e\u003e[O:1]=[C:2]([O:…",
          "original_id": "natcomm_2"
        },
        {
          "r_id": "natcomm_4",
          "reactions": "CCOC(=O)CCN(C)C(=O)c1ccc(NC(c2oc3ccc(F)cc3c2C)C(CC)CC)cc1.O\u003e\u003eCCC(CC)C(Nc1ccc(C(=O)N(C)CCC(=O)O)cc1)c1oc2ccc(F)cc2c1C",
          "ground_truth": "[CH3:2][CH2:3][O:4][C:5](=[O:6])[CH2:7][CH2:8][N:9]([CH3:10])[C:11](=[O:12])[c:13]1[cH:14][cH:15][c:16]([NH:17][CH:18]([CH:19]([CH2:20][CH3:21])[CH2:22][CH3:23])[c:24]2[o:25][c:26]3[cH:27][cH:28][c:29]([F:30])[cH:31][c:32]3[c:33]2[CH3:34])[cH:35][cH:36]1.[OH2:1]\u003e\u003e[OH:1][C:5](=[O:6])[CH2:7][CH2:8][N:9]([CH3:10])[C:11](…",
          "rxn_mapper": "CC[O:20][C:18](=[O:19])[CH2:17][CH2:16][N:14]([CH3:15])[C:12](=[O:13])[c:11]1[cH:10][cH:9][c:8]([NH:7][CH:6]([c:23]2[o:24][c:25]3[cH:26][cH:27][c:28]([F:29])[cH:30][c:31]3[c:32]2[CH3:33])[CH:3]([CH2:2][CH3:1])[CH2:4][CH3:5])[cH:22][cH:21]1.O\u003e\u003e[CH3:1][CH2:2][CH:3]([CH2:4][CH3:5])[CH:6]([NH:7][c:8]1[cH:9][cH:10][c:11]([…",
          "graphormer": "[CH3:31][CH2:30][CH:29]([CH2:32][CH3:33])[CH:17]([NH:16][c:15]1[cH:34][cH:35][c:12]([cH:13][cH:14]1)[C:10]([N:8]([CH2:7][CH2:6][C:4]([O:3][CH2:2][CH3:1])=[O:5])[CH3:9])=[O:11])[c:18]1[o:19][c:20]2[c:26]([cH:25][c:23]([F:24])[cH:22][cH:21]2)[c:27]1[CH3:28].[OH2:36]\u003e\u003e[CH3:31][CH2:30][CH:29]([CH2:32][CH3:33])[CH:17]([NH:…",
          "local_mapper": "CCO[C:18](=[O:19])[CH2:17][CH2:16][N:14]([CH3:15])[C:12](=[O:13])[c:11]1[cH:21][cH:22][c:8]([NH:7][CH:6]([c:23]2[o:24][c:25]3[cH:26][cH:27][c:28]([F:29])[cH:30][c:31]3[c:32]2[CH3:33])[CH:3]([CH2:2][CH3:1])[CH2:4][CH3:5])[cH:9][cH:10]1.[OH2:20]\u003e\u003e[CH3:1][CH2:2][CH:3]([CH2:4][CH3:5])[CH:6]([NH:7][c:8]1[cH:9][cH:10][c:11]…",
          "rdt": "[O:1]=[C:2]([O:3][CH2:34][CH3:35])[CH2:4][CH2:5][N:6]([C:7](=[O:8])[c:9]1[cH:10][cH:11][c:12]([cH:13][cH:14]1)[NH:15][CH:16]([c:17]2[o:18][c:19]3[cH:20][cH:21][c:22]([F:23])[cH:24][c:25]3[c:26]2[CH3:27])[CH:28]([CH2:29][CH3:30])[CH2:31][CH3:32])[CH3:33].[OH2:36]\u003e\u003e[O:1]=[C:2]([OH:3])[CH2:4][CH2:5][N:6]([C:7](=[O:8])[c:…",
          "original_id": "natcomm_3"
        },
        {
          "r_id": "natcomm_5",
          "reactions": "COC(=O)C(CC(C)C)NCc1ccc(Br)cc1.O\u003e\u003eCC(C)CC(NCc1ccc(Br)cc1)C(=O)O",
          "ground_truth": "[CH3:2][O:3][C:4](=[O:5])[CH:6]([CH2:7][CH:8]([CH3:9])[CH3:10])[NH:11][CH2:12][c:13]1[cH:14][cH:15][c:16]([Br:17])[cH:18][cH:19]1.[OH2:1]\u003e\u003e[OH:1][C:4](=[O:5])[CH:6]([CH2:7][CH:8]([CH3:9])[CH3:10])[NH:11][CH2:12][c:13]1[cH:14][cH:15][c:16]([Br:17])[cH:18][cH:19]1",
          "rxn_mapper": "C[O:17][C:15](=[O:16])[CH:5]([CH2:4][CH:2]([CH3:1])[CH3:3])[NH:6][CH2:7][c:8]1[cH:9][cH:10][c:11]([Br:12])[cH:13][cH:14]1.O\u003e\u003e[CH3:1][CH:2]([CH3:3])[CH2:4][CH:5]([NH:6][CH2:7][c:8]1[cH:9][cH:10][c:11]([Br:12])[cH:13][cH:14]1)[C:15](=[O:16])[OH:17]",
          "graphormer": "[OH2:19].[cH:14]1[cH:13][c:12]([cH:18][cH:17][c:15]1[Br:16])[CH2:11][NH:10][CH:5]([C:3](=[O:4])[O:2][CH3:1])[CH2:6][CH:7]([CH3:8])[CH3:9]\u003e\u003e[cH:14]1[cH:13][c:12]([cH:18][cH:17][c:15]1[Br:16])[CH2:11][NH:10][CH:5]([C:3]([OH:19])=[O:4])[CH2:6][CH:7]([CH3:8])[CH3:9]",
          "local_mapper": "CO[C:15](=[O:16])[CH:5]([CH2:4][CH:2]([CH3:1])[CH3:3])[NH:6][CH2:7][c:8]1[cH:9][cH:10][c:11]([Br:12])[cH:13][cH:14]1.[OH2:17]\u003e\u003e[CH3:1][CH:2]([CH3:3])[CH2:4][CH:5]([NH:6][CH2:7][c:8]1[cH:9][cH:10][c:11]([Br:12])[cH:13][cH:14]1)[C:15](=[O:16])[OH:17]",
          "rdt": "[O:1]=[C:2]([O:3][CH3:18])[CH:4]([NH:5][CH2:6][c:7]1[cH:8][cH:9][c:10]([Br:11])[cH:12][cH:13]1)[CH2:14][CH:15]([CH3:16])[CH3:17].[OH2:19]\u003e\u003e[O:1]=[C:2]([OH:3])[CH:4]([NH:5][CH2:6][c:7]1[cH:8][cH:9][c:10]([Br:11])[cH:12][cH:13]1)[CH2:14][CH:15]([CH3:16])[CH3:17]",
          "original_id": "natcomm_4"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "reactions": 0,
        "ground_truth": 0,
        "rxn_mapper": 0,
        "graphormer": 0,
        "local_mapper": 0,
        "rdt": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 491,
          "unique": 491,
          "top": [
            {
              "value": "[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([CH:19]([OH:20])[c:21]3[cH:22][cH:23][cH:24][c:25]([F:26])[cH:27]3)[cH:15][cH:16][c:17]2[cH:18]1\u003e\u003e[CH3:1][CH:2]1[CH2:3][CH2:4][CH2:5][N:6]1[CH2:7][CH2:8][c:9]1[cH:10][cH:11][c:12]2[cH:13][c:14]([C:19](=[O:20])[c:21]3[cH:22][cH:23][cH:24][c:25]([F:26])[cH:27]3)[cH:15][cH:16][c:17]2[cH:18]1",
              "count": 1
            },
            {
              "value": "[CH3:2][CH2:3][O:4][C:5](=[O:6])[C:7]([CH3:8])([CH3:9])[O:10][c:11]1[cH:12][cH:13][c:14]([CH3:15])[n:16][cH:17]1.[OH2:1]\u003e\u003e[OH:1][C:5](=[O:6])[C:7]([CH3:8])([CH3:9])[O:10][c:11]1[cH:12][cH:13][c:14]([CH3:15])[n:16][cH:17]1",
              "count": 1
            },
            {
              "value": "[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([CH:18]([CH3:19])[CH3:20])[cH:16][n:17]2)[c:21]([O:22][c:23]2[cH:24][cH:25][cH:26][cH:27][c:28]2[O:29][CH3:30])[c:31]([O:32][CH2:33][CH2:34][O:35][CH:36]2[CH2:37][CH2:38][CH2:39][CH2:40][O:41]2)[cH:42]1\u003e\u003e[CH3:1][O:2][C:3](=[O:4])[c:5]1[cH:6][c:7]([NH:8][S:9](=[O:10])(=[O:11])[c:12]2[cH:13][cH:14][c:15]([CH:18]([CH3:19])[CH3:20])[cH:16][n:17]2)[c:21]([O:22][c:23]2[cH:24][cH:25][cH:26][cH:27][c:28]2[O:29][CH3:30])[c:31]([O:32][CH2:33][CH2:34][OH:35])[cH:42]1",
              "count": 1
            },
            {
              "value": "[CH3:2][CH2:3][O:4][C:5](=[O:6])[CH2:7][CH2:8][N:9]([CH3:10])[C:11](=[O:12])[c:13]1[cH:14][cH:15][c:16]([NH:17][CH:18]([CH:19]([CH2:20][CH3:21])[CH2:22][CH3:23])[c:24]2[o:25][c:26]3[cH:27][cH:28][c:29]([F:30])[cH:31][c:32]3[c:33]2[CH3:34])[cH:35][cH:36]1.[OH2:1]\u003e\u003e[OH:1][C:5](=[O:6])[CH2:7][CH2:8][N:9]([CH3:10])[C:11](=[O:12])[c:13]1[cH:14][cH:15][c:16]([NH:17][CH:18]([CH:19]([CH2:20][CH3:21])[CH2:22][CH3:23])[c:24]2[o:25][c:26]3[cH:27][cH:28][c:29]([F:30])[cH:31][c:32]3[c:33]2[CH3:34])[cH:35][cH:36]1",
              "count": 1
            },
            {
              "value": "[CH3:2][O:3][C:4](=[O:5])[CH:6]([CH2:7][CH:8]([CH3:9])[CH3:10])[NH:11][CH2:12][c:13]1[cH:14][cH:15][c:16]([Br:17])[cH:18][cH:19]1.[OH2:1]\u003e\u003e[OH:1][C:4](=[O:5])[CH:6]([CH2:7][CH:8]([CH3:9])[CH3:10])[NH:11][CH2:12][c:13]1[cH:14][cH:15][c:16]([Br:17])[cH:18][cH:19]1",
              "count": 1
            },
            {
              "value": "[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]2[c:7]([O:8][CH2:9][CH2:10][n:11]3[cH:12][c:13]([CH:18]4[O:19][CH2:20][CH2:21][CH:22]=[CH:23]4)[cH:14][cH:15][c:16]3=[O:17])[cH:24][cH:25][n:26][c:27]2[cH:28]1\u003e\u003e[CH3:1][O:2][c:3]1[cH:4][cH:5][c:6]2[c:7]([O:8][CH2:9][CH2:10][n:11]3[cH:12][c:13]([CH:18]4[O:19][CH2:20][CH2:21][CH2:22][CH2:23]4)[cH:14][cH:15][c:16]3=[O:17])[cH:24][cH:25][n:26][c:27]2[cH:28]1",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([CH3:3])([CH3:4])[O:5][C:6](=[O:7])[NH:8][CH:9]1[CH2:10][CH2:11][N:12]([N:13]=[C:14]2[CH2:15][CH2:16][N:17]([c:20]3[cH:21][cH:22][n:23][cH:24][cH:25]3)[CH2:18][CH2:19]2)[C:26]1=[O:27]\u003e\u003e[CH3:1][C:2]([CH3:3])([CH3:4])[O:5][C:6](=[O:7])[NH:8][CH:9]1[CH2:10][CH2:11][N:12]([NH:13][CH:14]2[CH2:15][CH2:16][N:17]([c:20]3[cH:21][cH:22][n:23][cH:24][cH:25]3)[CH2:18][CH2:19]2)[C:26]1=[O:27]",
              "count": 1
            },
            {
              "value": "[CH3:2][O:3][C:4](=[O:5])[CH2:6][CH:7]1[NH:8][c:9]2[cH:10][cH:11][c:12]([C:20](=[O:21])[NH:22][CH2:23][c:24]3[cH:25][c:26]4[cH:27][cH:28][cH:29][cH:30][c:31]4[nH:32]3)[cH:13][c:14]2[CH2:15][N:16]([CH3:17])[C:18]1=[O:19].[OH2:1]\u003e\u003e[OH:1][C:4](=[O:5])[CH2:6][CH:7]1[NH:8][c:9]2[cH:10][cH:11][c:12]([C:20](=[O:21])[NH:22][CH2:23][c:24]3[cH:25][c:26]4[cH:27][cH:28][cH:29][cH:30][c:31]4[nH:32]3)[cH:13][c:14]2[CH2:15][N:16]([CH3:17])[C:18]1=[O:19]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "reactions",
      "reaction_text": "CC1CCCN1CCc1ccc2cc(C(O)c3cccc(F)c3)ccc2c1\u003e\u003eCC1CCCN1CCc1ccc2cc(C(=O)c3cccc(F)c3)ccc2c1",
      "depiction": "_static/catalog-reactions/aam-natcomm.svg"
    },
    {
      "id": "aam/recon3d",
      "task": "aam",
      "name": "recon3d",
      "title": "Recon3D atom mapping",
      "description": "Biochemical atom-mapping benchmark derived from Recon3D reactions.",
      "benchmark_role": "Compare atom mappers on metabolic reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "litsa2018machine"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 382,
      "size": 230314,
      "sha256": "a5dc370de65eb8efde9ecd703ef1f2a021d5713b850944530092798628dea45e",
      "columns": [
        "r_id",
        "ground_truth",
        "reactions",
        "rxn_mapper",
        "graphormer",
        "local_mapper",
        "rdt",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactions": {
          "role": "reaction",
          "description": "Reaction SMILES string retained under the upstream plural field name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by RXNMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "graphormer": {
          "role": "prediction",
          "description": "Mapping predicted by Graphormer.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "local_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by LocalMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rdt": {
          "role": "prediction",
          "description": "Mapping predicted by RDT.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "recon3d_1",
          "ground_truth": "[OH2:1].[O:1]=[P:44]([O-:1])([O-:1])[O:43][CH:42]1[CH:31]([N:32]2[CH:33]=[N:34][C:35]3=[C:36]([NH2:41])[N:37]=[CH:38][N:39]=[C:40]23)[O:30][CH:29]([CH2:28][O:27][P:24]([O:23][P:20]([O:19][CH2:18][CH:6]2[CH:4]([OH:5])[CH:3]([OH:2])[CH:8]([N+:9]3=[CH:10][C:11]([C:15](=[O:16])[NH2:17])=[CH:12][CH:13]=[CH:14]3)[O:7]2)(=[O…",
          "reactions": "NC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)([O-])OCC3OC(n4cnc5c(N)ncnc54)C(OP(=O)([O-])[O-])C3O)C(O)C2O)c1.O\u003e\u003eNC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)([O-])OCC3OC(n4cnc5c(N)ncnc54)C(O)C3O)C(O)C2O)c1.O=P([O-])([O-])O",
          "rxn_mapper": "[NH2:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([CH:9]2[O:10][CH:11]([CH2:12][O:13][P:14](=[O:15])([O-:16])[O:17][P:18](=[O:19])([O-:20])[O:21][CH2:22][CH:23]3[O:24][CH:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[CH:36]([O:37][P:46](=[O:45])([O-:47])[O-:49])[CH:38]3[OH:39])[CH:40]([O…",
          "graphormer": "[O-:40][P:38]([O-:41])([O:37][CH:36]1[CH:25]([O:24][CH:23]([CH:42]1[OH:43])[CH2:22][O:21][P:18]([O:17][P:14]([O-:16])(=[O:15])[O:13][CH2:12][CH:11]1[CH:44]([CH:46]([OH:47])[CH:9]([O:10]1)[n+:8]1[cH:7][cH:6][cH:5][c:4]([C:2](=[O:3])[NH2:1])[cH:48]1)[OH:45])([O-:20])=[O:19])[n:26]1[cH:27][n:28][c:29]2[c:35]1[n:34][cH:33…",
          "local_mapper": "[NH2:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([CH:9]2[O:10][CH:11]([CH2:12][O:13][P:14](=[O:15])([O-:16])[O:17][P:18](=[O:19])([O-:20])[O:21][CH2:22][CH:23]3[O:24][CH:25]([n:26]4[cH:27][n:28][c:29]5[c:30]([NH2:31])[n:32][cH:33][n:34][c:35]45)[CH:36]([O:37][P:46](=[O:45])([O-:47])[O-:48])[CH:38]3[OH:39])[CH:40]([O…",
          "rdt": "[O:1]=[C:2]([NH2:3])[c:4]1[cH:5][cH:6][cH:7][n+:8]([cH:9]1)[CH:10]2[O:11][CH:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][CH:24]3[O:25][CH:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([n:32][cH:33][n:34][c:35]45)[NH2:36])[CH:37]([O:38][P:39](=[O:40])([O-:41])[O-:42])[CH:43]3[OH:44])[…",
          "original_id": "HMR_4270"
        },
        {
          "r_id": "recon3d_2",
          "ground_truth": "[CH2:1]([C:2](=[O:3])[O-:3])[CH2:5][C:6](=[O:7])[C:8](=[O:9])[O-:9].[NH3+:11][C@H:12]([C:13](=[O:14])[O-:14])[CH2:16][S:17](=[O:18])(=[O:18])[O-:18]\u003e\u003e[O:7]=[C:12]([C:13](=[O:14])[O-:14])[CH2:16][S:17](=[O:18])(=[O:18])[O-:18].[CH2:1]([C:2](=[O:3])[O-:3])[CH2:5][C@@H:6]([C:8](=[O:9])[O-:9])[NH3+:11]",
          "reactions": "O=C([O-])CCC(=O)C(=O)[O-].[NH3+][C@@H](CS(=O)(=O)[O-])C(=O)[O-]\u003e\u003eO=C([O-])C(=O)CS(=O)(=O)[O-].[NH3+][C@@H](CCC(=O)[O-])C(=O)[O-]",
          "rxn_mapper": "[O:16]=[C:15]([O-:17])[CH2:14][CH2:13][C:4](=[O:5])[C:2](=[O:1])[O-:3].[NH3+:11][C@@H:12]([CH2:6][S:7](=[O:8])(=[O:9])[O-:10])[C:18](=[O:19])[O-:20]\u003e\u003e[O:1]=[C:2]([O-:3])[C:4](=[O:5])[CH2:6][S:7](=[O:8])(=[O:9])[O-:10].[NH3+:11][C@@H:12]([CH2:13][CH2:14][C:15](=[O:16])[O-:17])[C:18](=[O:19])[O-:20]",
          "graphormer": "[O:15]=[S:14](=[O:16])([CH2:13][C@H:12]([NH3+:11])[C:18](=[O:19])[O-:20])[O-:17].[O:9]=[C:8]([C:6](=[O:7])[CH2:5][CH2:4][C:2]([O-:3])=[O:1])[O-:10]\u003e\u003e[NH3+:11][C@@H:6]([CH2:5][CH2:4][C:2]([O-:3])=[O:1])[C:18]([O-:20])=[O:19].[O:15]=[S:14](=[O:16])([O-:17])[CH2:13][C:12]([C:8]([O-:10])=[O:9])=[O:7]",
          "local_mapper": "[O:16]=[C:15]([O-:17])[CH2:14][CH2:13][C:4](=[O:5])[C:2](=[O:1])[O-:3].[NH3+:11][C@@H:12]([CH2:6][S:7](=[O:8])(=[O:9])[O-:10])[C:18](=[O:19])[O-:20]\u003e\u003e[O:1]=[C:2]([O-:3])[C:4](=[O:5])[CH2:6][S:7](=[O:8])(=[O:9])[O-:10].[NH3+:11][C@@H:12]([CH2:13][CH2:14][C:15](=[O:16])[O-:17])[C:18](=[O:19])[O-:20]",
          "rdt": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[CH2:6][S:7](=[O:8])(=[O:9])[O-:10].[O:11]=[C:12]([O-:13])[C:14](=[O:15])[CH2:16][CH2:17][C:18](=[O:19])[O-:20]\u003e\u003e[O:1]=[C:2]([O-:3])[C:4](=[O:15])[CH2:6][S:7]([O-:10])(=[O:8])=[O:9].[O-:13][C:12](=[O:11])[C@@H:14]([NH3+:5])[CH2:16][CH2:17][C:18]([O-:20])=[O:19]",
          "original_id": "LCYSTATm"
        },
        {
          "r_id": "recon3d_3",
          "ground_truth": "[OH2:1].[O:1]=[C:9]([C:8]1=[CH:7][CH:6]=[CH:5][CH:4]=[C:3]1[NH2:2])[CH2:11][C@@H:12]([C:13](=[O:14])[O-:14])[NH3+:16]\u003e\u003e[CH3:11][C@@H:12]([C:13](=[O:14])[O-:14])[NH3+:16].[O:1]=[C:9]([O-:1])[C:8]1=[C:3]([NH2:2])[CH:4]=[CH:5][CH:6]=[CH:7]1",
          "reactions": "Nc1ccccc1C(=O)C[C@H]([NH3+])C(=O)[O-].O\u003e\u003eC[C@H]([NH3+])C(=O)[O-].Nc1ccccc1C(=O)[O-]",
          "rxn_mapper": "[NH2:7][c:8]1[cH:9][cH:10][cH:11][cH:12][c:13]1[C:14](=[O:15])[CH2:1][C@H:2]([NH3+:3])[C:4](=[O:5])[O-:6].[OH2:16]\u003e\u003e[CH3:1][C@H:2]([NH3+:3])[C:4](=[O:5])[O-:6].[NH2:7][c:8]1[cH:9][cH:10][cH:11][cH:12][c:13]1[C:14](=[O:15])[O-:16]",
          "graphormer": "[OH2:16].[cH:5]1[cH:4][cH:3][c:2]([c:7]([C:8](=[O:9])[CH2:10][C@@H:11]([C:13]([O-:15])=[O:14])[NH3+:12])[cH:6]1)[NH2:1]\u003e\u003e[O-:15][C:13](=[O:14])[C@@H:11]([NH3+:12])[CH3:10].[cH:5]1[cH:6][c:7]([c:2]([cH:3][cH:4]1)[NH2:1])[C:8](=[O:9])[O-:16]",
          "local_mapper": "[NH2:7][c:8]1[cH:9][cH:10][cH:11][cH:12][c:13]1[C:14](=[O:15])[CH2:1][C@H:2]([NH3+:3])[C:4](=[O:5])[O-:6].[OH2:16]\u003e\u003e[CH3:1][C@H:2]([NH3+:3])[C:4](=[O:5])[O-:6].[NH2:7][c:8]1[cH:9][cH:10][cH:11][cH:12][c:13]1[C:14](=[O:15])[O-:16]",
          "rdt": "[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[CH2:6][C:7](=[O:8])[c:9]1[cH:10][cH:11][cH:12][cH:13][c:14]1[NH2:15].[OH2:16]\u003e\u003e[C:7](=[O:8])([O-:16])[c:9]1[cH:10][cH:11][cH:12][cH:13][c:14]1[NH2:15].[O:1]=[C:2]([O-:3])[C@@H:4]([NH3+:5])[CH3:6]",
          "original_id": "KYN"
        },
        {
          "r_id": "recon3d_4",
          "ground_truth": "[OH2:1].[O:1]=[P:18]([O-:1])([O-:1])[O:15][P:14]([O:13][P:10]([O:9][CH2:8][C@@H:7]1[CH:3]([OH:2])[CH2:4][C@H:5]([N:22]2[CH:23]=[C:24]([CH3:30])[C:25](=[O:26])[NH:27][C:28]2=[O:29])[O:6]1)(=[O:11])[O-:11])(=[O:15])[O-:15]\u003e\u003e[O:1]=[P:18]([O-:1])([O-:1])[OH:1].[OH:2][CH:3]1[CH2:4][C@H:5]([N:22]2[CH:23]=[C:24]([CH3:30])[C:…",
          "reactions": "Cc1cn([C@H]2CC(O)[C@@H](COP(=O)([O-])OP(=O)([O-])OP(=O)([O-])[O-])O2)c(=O)[nH]c1=O.O\u003e\u003eCc1cn([C@H]2CC(O)[C@@H](COP(=O)([O-])OP(=O)([O-])[O-])O2)c(=O)[nH]c1=O.O=P([O-])([O-])O",
          "rxn_mapper": "[CH3:1][c:2]1[cH:3][n:4]([C@H:5]2[CH2:6][CH:7]([OH:8])[C@@H:9]([CH2:10][O:11][P:12](=[O:13])([O-:14])[O:15][P:16](=[O:17])([O-:18])[O:19][P:27](=[O:26])([O-:28])[O-:30])[O:20]2)[c:21](=[O:22])[nH:23][c:24]1=[O:25].[OH2:29]\u003e\u003e[CH3:1][c:2]1[cH:3][n:4]([C@H:5]2[CH2:6][CH:7]([OH:8])[C@@H:9]([CH2:10][O:11][P:12](=[O:13])([O…",
          "graphormer": "[O-:22][P:20]([O-:23])(=[O:21])[O:19][P:16]([O-:18])([O:15][P:12]([O:11][CH2:10][C@@H:9]1[CH:7]([CH2:6][C@H:5]([n:4]2[cH:3][c:2]([c:28]([nH:27][c:25]2=[O:26])=[O:29])[CH3:1])[O:24]1)[OH:8])(=[O:13])[O-:14])=[O:17].[OH2:30]\u003e\u003e[O-:17][P:16]([O-:18])([O:15][P:12]([O-:14])([O:11][CH2:10][C@H:9]1[O:24][C@@H:5]([n:4]2[cH:3][…",
          "local_mapper": "[CH3:1][c:2]1[cH:3][n:4]([C@H:5]2[CH2:6][CH:7]([OH:8])[C@@H:9]([CH2:10][O:11][P:12](=[O:13])([O-:14])[O:15][P:16](=[O:17])([O-:18])[O:30][P:27](=[O:26])([O-:28])[O-:29])[O:20]2)[c:21](=[O:22])[nH:23][c:24]1=[O:25].[OH2:19]\u003e\u003e[CH3:1][c:2]1[cH:3][n:4]([C@H:5]2[CH2:6][CH:7]([OH:8])[C@@H:9]([CH2:10][O:11][P:12](=[O:13])([O…",
          "rdt": "[O:1]=[c:2]1[nH:3][c:4](=[O:5])[n:6]([cH:7][c:8]1[CH3:9])[C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][P:23](=[O:24])([O-:25])[O-:26])[CH:27]([OH:28])[CH2:29]2.[OH2:30]\u003e\u003e[O:1]=[c:2]1[nH:3][c:4](=[O:5])[n:6]([cH:7][c:8]1[CH3:9])[C@@H:10]2[O:11][C@H:12]([CH2:13][O:14…",
          "original_id": "r0497"
        },
        {
          "r_id": "recon3d_5",
          "ground_truth": "[O:1]=[O:1].[OH:3][CH2:4][C@:5]12[C:6]3=[C:7]([CH2:8][CH2:9][C@:10]1([CH3:11])[CH:12]([C@H:15]([CH3:16])[CH2:17][CH2:18][CH:19]=[C:20]([CH3:21])[CH3:21])[CH2:13][CH2:14]2)[C@@:23]1([CH3:24])[CH2:25][CH2:26][C@H:27]([OH:28])[C:29]([CH3:30])([CH3:30])[CH:32]1[CH2:33][CH2:34]3.[OH:35][C@H:36]1[C@H:37]([N:74]2[CH:75]=[CH:…",
          "reactions": "CC(C)=CCC[C@@H](C)C1CC[C@@]2(CO)C3=C(CC[C@]12C)[C@@]1(C)CC[C@H](O)C(C)(C)C1CC3.NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](OP(=O)([O-])[O-])[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1.O=O\u003e\u003eCC(C)=CCC[C@@H](C)C1CC[C@@]2(C=O)C3=C(CC[C@]12C)[C@@]1(C)CC[C@H](O)C(C)(C)C1CC3.NC(=O)c1ccc[n+](…",
          "rxn_mapper": "[CH3:1][C:2]([CH3:3])=[CH:4][CH2:5][CH2:6][C@@H:7]([CH3:8])[CH:9]1[CH2:10][CH2:11][C@@:12]2([CH2:13][OH:14])[C:15]3=[C:16]([CH2:17][CH2:18][C@:19]12[CH3:20])[C@@:21]1([CH3:22])[CH2:23][CH2:24][C@H:25]([OH:26])[C:27]([CH3:28])([CH3:29])[CH:30]1[CH2:31][CH2:32]3.[NH2:33][C:34](=[O:35])[C:36]1=[CH:80][N:40]([C@@H:41]2[O:…",
          "graphormer": "[CH3:1][C:2]([CH3:3])=[CH:4][CH2:5][CH2:6][C@@H:7]([CH3:8])[CH:9]1[C@@:19]2([C@:12]([CH2:13][OH:14])([C:15]=3[CH2:32][CH2:31][CH:30]4[C@:21]([CH3:22])([CH2:23][CH2:24][C@H:25]([OH:26])[C:27]4([CH3:28])[CH3:29])[C:16]=3[CH2:17][CH2:18]2)[CH2:11][CH2:10]1)[CH3:20].[O-:70][P:68]([O-:71])([O:67][C@H:66]1[C@@H:55]([O:54][C…",
          "local_mapper": "[CH3:1][C:2]([CH3:3])=[CH:4][CH2:5][CH2:6][C@@H:7]([CH3:8])[CH:9]1[CH2:10][CH2:11][C@@:12]2([CH2:13][OH:14])[C:15]3=[C:16]([CH2:17][CH2:18][C@:19]12[CH3:20])[C@@:21]1([CH3:22])[CH2:23][CH2:24][C@H:25]([OH:26])[C:27]([CH3:28])([CH3:29])[CH:30]1[CH2:31][CH2:32]3.[NH2:33][C:34](=[O:35])[C:36]1=[CH:80][N:40]([C@@H:41]2[O:…",
          "rdt": "[O:1]=[C:2]([NH2:3])[C:4]1=[CH:5][N:6]([CH:7]=[CH:8][CH2:9]1)[C@@H:10]2[O:11][C@H:12]([CH2:13][O:14][P:15](=[O:16])([O-:17])[O:18][P:19](=[O:20])([O-:21])[O:22][CH2:23][C@H:24]3[O:25][C@@H:26]([n:27]4[cH:28][n:29][c:30]5[c:31]([n:32][cH:33][n:34][c:35]45)[NH2:36])[C@H:37]([O:38][P:39](=[O:40])([O-:41])[O-:42])[C@@H:43…",
          "original_id": "HMR_1478"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "reactions": 0,
        "rxn_mapper": 0,
        "graphormer": 0,
        "local_mapper": 0,
        "rdt": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 382,
          "unique": 378,
          "top": [
            {
              "value": "[OH:1][C@@H:2]1[CH2:3][C:4]2=[CH:5][CH:6]=[C:7]3[CH:8]4[CH2:9][CH2:10][C@H:11]([C@H:12]([CH3:13])[CH2:14][CH2:15][CH:16]=[C:17]([CH3:18])[CH3:18])[C@@:20]4([CH3:21])[CH2:22][CH2:23][CH:24]3[C@@:25]2([CH3:26])[CH2:27][CH2:28]1.[OH:29][C@H:30]1[C@H:31]([N:68]2[CH:69]=[CH:70][CH2:71][C:72]([C:74](=[O:75])[NH2:76])=[CH:73]2)[O:32][C@H:33]([CH2:34][O:35][P:36](=[O:37])([O-:37])[O:39][P:40](=[O:41])([O-:41])[O:43][CH2:44][C@H:45]2[O:46][C@@H:47]([N:48]3[CH:49]=[N:50][C:51]4=[C:52]([NH2:57])[N:53]=[CH:54][N:55]=[C:56]34)[C@H:58]([O:59][P:60](=[O:61])([O-:61])[O-:61])[C@@H:64]2[OH:65])[C@H:66]1[OH:67]\u003e\u003e[OH:1][C@@H:2]1[CH2:3][C:4]2=[CH:5][CH2:6][CH:7]3[CH:8]4[CH2:9][CH2:10][C@H:11]([C@H:12]([CH3:13])[CH2:14][CH2:15][CH:16]=[C:17]([CH3:18])[CH3:18])[C@@:20]4([CH3:21])[CH2:22][CH2:23][CH:24]3[C@@:25]2([CH3:26])[CH2:27][CH2:28]1.[OH:29][C@H:30]1[C@H:31]([N+:68]2=[CH:73][C:72]([C:74](=[O:75])[NH2:76])=[CH:71][CH:70]=[CH:69]2)[O:32][C@H:33]([CH2:34][O:35][P:36](=[O:37])([O-:37])[O:39][P:40](=[O:41])([O-:41])[O:43][CH2:44][C@H:45]2[O:46][C@@H:47]([N:48]3[CH:49]=[N:50][C:51]4=[C:52]([NH2:57])[N:53]=[CH:54][N:55]=[C:56]34)[C@H:58]([O:59][P:60](=[O:61])([O-:61])[O-:61])[C@@H:64]2[OH:65])[C@H:66]1[OH:67]",
              "count": 2
            },
            {
              "value": "[OH:1][C@@H:2](/[CH:3]=[CH:4]\\[CH:5]=[CH:6]\\[CH2:7][CH2:8][C:9](=[O:10])[CH2:11]/[CH:12]=[CH:13]\\[CH2:14][CH2:15][CH2:16][CH2:17][CH3:18])[CH2:19][CH2:20][CH2:21][C:22](=[O:23])[O-:23].[OH:25][C@H:26]1[C@H:27]([N:64]2[CH:65]=[CH:66][CH2:67][C:68]([C:70](=[O:71])[NH2:72])=[CH:69]2)[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([O-:33])[O:35][P:36](=[O:37])([O-:37])[O:39][CH2:40][C@H:41]2[O:42][C@@H:43]([N:44]3[CH:45]=[N:46][C:47]4=[C:48]([NH2:53])[N:49]=[CH:50][N:51]=[C:52]34)[C@H:54]([O:55][P:56](=[O:57])([O-:57])[O-:57])[C@@H:60]2[OH:61])[C@H:62]1[OH:63]\u003e\u003e[OH:1][C@@H:2](/[CH:3]=[CH:4]\\[CH:5]=[CH:6]\\[CH2:7][CH2:8][C@@H:9]([OH:10])[CH2:11]/[CH:12]=[CH:13]\\[CH2:14][CH2:15][CH2:16][CH2:17][CH3:18])[CH2:19][CH2:20][CH2:21][C:22](=[O:23])[O-:23].[OH:25][C@H:26]1[C@H:27]([N+:64]2=[CH:69][C:68]([C:70](=[O:71])[NH2:72])=[CH:67][CH:66]=[CH:65]2)[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([O-:33])[O:35][P:36](=[O:37])([O-:37])[O:39][CH2:40][C@H:41]2[O:42][C@@H:43]([N:44]3[CH:45]=[N:46][C:47]4=[C:48]([NH2:53])[N:49]=[CH:50][N:51]=[C:52]34)[C@H:54]([O:55][P:56](=[O:57])([O-:57])[O-:57])[C@@H:60]2[OH:61])[C@H:62]1[OH:63]",
              "count": 2
            },
            {
              "value": "[OH:1][C@@H:2](/[CH:3]=[CH:4]/[CH:5]=[CH:6]/[CH:7]=[CH:8]/[C:9](=[O:10])[CH2:11][CH2:12][CH2:13][C:14](=[O:15])[O-:15])[CH2:17]/[CH:18]=[CH:19]\\[CH2:20][CH2:21][CH2:22][CH2:23][CH3:24].[OH:25][C@H:26]1[C@H:27]([N:64]2[CH:65]=[CH:66][CH2:67][C:68]([C:70](=[O:71])[NH2:72])=[CH:69]2)[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([O-:33])[O:35][P:36](=[O:37])([O-:37])[O:39][CH2:40][C@H:41]2[O:42][C@@H:43]([N:44]3[CH:45]=[N:46][C:47]4=[C:48]([NH2:53])[N:49]=[CH:50][N:51]=[C:52]34)[C@H:54]([O:55][P:56](=[O:57])([O-:57])[O-:57])[C@@H:60]2[OH:61])[C@H:62]1[OH:63]\u003e\u003e[OH:1][C@@H:2](/[CH:3]=[CH:4]/[CH:5]=[CH:6]/[CH2:7][CH2:8][C:9](=[O:10])[CH2:11][CH2:12][CH2:13][C:14](=[O:15])[O-:15])[CH2:17]/[CH:18]=[CH:19]/[CH2:20][CH2:21][CH2:22][CH2:23][CH3:24].[OH:25][C@H:26]1[C@H:27]([N+:64]2=[CH:69][C:68]([C:70](=[O:71])[NH2:72])=[CH:67][CH:66]=[CH:65]2)[O:28][C@H:29]([CH2:30][O:31][P:32](=[O:33])([O-:33])[O:35][P:36](=[O:37])([O-:37])[O:39][CH2:40][C@H:41]2[O:42][C@@H:43]([N:44]3[CH:45]=[N:46][C:47]4=[C:48]([NH2:53])[N:49]=[CH:50][N:51]=[C:52]34)[C@H:54]([O:55][P:56](=[O:57])([O-:57])[O-:57])[C@@H:60]2[OH:61])[C@H:62]1[OH:63]",
              "count": 2
            },
            {
              "value": "[O:1]=[O:1].[CH:3](=[O:4])/[CH:5]=[C:6](/[CH:7]=[CH:8]/[CH:9]=[C:10](/[CH:11]=[CH:12]/[C:13]1=[C:14]([CH3:15])[CH2:16][CH2:17][CH2:18][C:19]1([CH3:20])[CH3:20])[CH3:22])[CH3:23].[OH:24][C@H:25]1[C@H:26]([N:63]2[CH:64]=[CH:65][CH2:66][C:67]([C:69](=[O:70])[NH2:71])=[CH:68]2)[O:27][C@H:28]([CH2:29][O:30][P:31](=[O:32])([O-:32])[O:34][P:35](=[O:36])([O-:36])[O:38][CH2:39][C@H:40]2[O:41][C@@H:42]([N:43]3[CH:44]=[N:45][C:46]4=[C:47]([NH2:52])[N:48]=[CH:49][N:50]=[C:51]34)[C@H:53]([O:54][P:55](=[O:56])([O-:56])[O-:56])[C@@H:59]2[OH:60])[C@H:61]1[OH:62]\u003e\u003e[OH2:1].[OH:1][CH:18]1[CH2:17][CH2:16][C:14]([CH3:15])=[C:13](/[CH:12]=[CH:11]/[C:10](=[CH:9]/[CH:8]=[CH:7]/[C:6](=[CH:5]/[CH:3]=[O:4])[CH3:23])[CH3:22])[C:19]1([CH3:20])[CH3:20].[OH:24][C@H:25]1[C@H:26]([N+:63]2=[CH:68][C:67]([C:69](=[O:70])[NH2:71])=[CH:66][CH:65]=[CH:64]2)[O:27][C@H:28]([CH2:29][O:30][P:31](=[O:32])([O-:32])[O:34][P:35](=[O:36])([O-:36])[O:38][CH2:39][C@H:40]2[O:41][C@@H:42]([N:43]3[CH:44]=[N:45][C:46]4=[C:47]([NH2:52])[N:48]=[CH:49][N:50]=[C:51]34)[C@H:53]([O:54][P:55](=[O:56])([O-:56])[O-:56])[C@@H:59]2[OH:60])[C@H:61]1[OH:62]",
              "count": 2
            },
            {
              "value": "[OH2:1].[O:1]=[P:44]([O-:1])([O-:1])[O:43][CH:42]1[CH:31]([N:32]2[CH:33]=[N:34][C:35]3=[C:36]([NH2:41])[N:37]=[CH:38][N:39]=[C:40]23)[O:30][CH:29]([CH2:28][O:27][P:24]([O:23][P:20]([O:19][CH2:18][CH:6]2[CH:4]([OH:5])[CH:3]([OH:2])[CH:8]([N+:9]3=[CH:10][C:11]([C:15](=[O:16])[NH2:17])=[CH:12][CH:13]=[CH:14]3)[O:7]2)(=[O:21])[O-:21])(=[O:25])[O-:25])[CH:48]1[OH:49]\u003e\u003e[O:1]=[P:44]([O-:1])([O-:1])[OH:1].[OH:2][CH:3]1[CH:4]([OH:5])[CH:6]([CH2:18][O:19][P:20](=[O:21])([O-:21])[O:23][P:24](=[O:25])([O-:25])[O:27][CH2:28][CH:29]2[O:30][CH:31]([N:32]3[CH:33]=[N:34][C:35]4=[C:36]([NH2:41])[N:37]=[CH:38][N:39]=[C:40]34)[CH:42]([OH:43])[CH:48]2[OH:49])[O:7][CH:8]1[N+:9]1=[CH:10][C:11]([C:15](=[O:16])[NH2:17])=[CH:12][CH:13]=[CH:14]1",
              "count": 1
            },
            {
              "value": "[CH2:1]([C:2](=[O:3])[O-:3])[CH2:5][C:6](=[O:7])[C:8](=[O:9])[O-:9].[NH3+:11][C@H:12]([C:13](=[O:14])[O-:14])[CH2:16][S:17](=[O:18])(=[O:18])[O-:18]\u003e\u003e[O:7]=[C:12]([C:13](=[O:14])[O-:14])[CH2:16][S:17](=[O:18])(=[O:18])[O-:18].[CH2:1]([C:2](=[O:3])[O-:3])[CH2:5][C@@H:6]([C:8](=[O:9])[O-:9])[NH3+:11]",
              "count": 1
            },
            {
              "value": "[OH2:1].[O:1]=[C:9]([C:8]1=[CH:7][CH:6]=[CH:5][CH:4]=[C:3]1[NH2:2])[CH2:11][C@@H:12]([C:13](=[O:14])[O-:14])[NH3+:16]\u003e\u003e[CH3:11][C@@H:12]([C:13](=[O:14])[O-:14])[NH3+:16].[O:1]=[C:9]([O-:1])[C:8]1=[C:3]([NH2:2])[CH:4]=[CH:5][CH:6]=[CH:7]1",
              "count": 1
            },
            {
              "value": "[OH2:1].[O:1]=[P:18]([O-:1])([O-:1])[O:15][P:14]([O:13][P:10]([O:9][CH2:8][C@@H:7]1[CH:3]([OH:2])[CH2:4][C@H:5]([N:22]2[CH:23]=[C:24]([CH3:30])[C:25](=[O:26])[NH:27][C:28]2=[O:29])[O:6]1)(=[O:11])[O-:11])(=[O:15])[O-:15]\u003e\u003e[O:1]=[P:18]([O-:1])([O-:1])[OH:1].[OH:2][CH:3]1[CH2:4][C@H:5]([N:22]2[CH:23]=[C:24]([CH3:30])[C:25](=[O:26])[NH:27][C:28]2=[O:29])[O:6][C@@H:7]1[CH2:8][O:9][P:10](=[O:11])([O-:11])[O:13][P:14](=[O:15])([O-:15])[O-:15]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "reactions",
      "reaction_text": "NC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)([O-])OCC3OC(n4cnc5c(N)ncnc54)C(OP(=O)([O-])[O-])C3O)C(O)C2O)c1.O\u003e\u003eNC(=O)c1ccc[n+](C2OC(COP(=O)([O-])OP(=O)([O-])OCC3OC(n4cnc5c(N)ncnc54)C(O)C3O)C(O)C2O)c1.O=P([O-])([O-])O",
      "depiction": "_static/catalog-reactions/aam-recon3d.svg"
    },
    {
      "id": "aam/uspto_3k",
      "task": "aam",
      "name": "uspto_3k",
      "title": "USPTO 3K atom mapping",
      "description": "USPTO-derived synthetic-chemistry atom-mapping benchmark.",
      "benchmark_role": "Compare mapper accuracy on a compact patent-reaction set.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "chen2024precise"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 3000,
      "size": 1039902,
      "sha256": "7d46de323ec918550fd742ea5e839fc976cd451058eca061b1e2023354698145",
      "columns": [
        "r_id",
        "ground_truth",
        "reactions",
        "rxn_mapper",
        "graphormer",
        "local_mapper",
        "rdt",
        "original_id"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactions": {
          "role": "reaction",
          "description": "Reaction SMILES string retained under the upstream plural field name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by RXNMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "graphormer": {
          "role": "prediction",
          "description": "Mapping predicted by Graphormer.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "local_mapper": {
          "role": "prediction",
          "description": "Mapping predicted by LocalMapper.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rdt": {
          "role": "prediction",
          "description": "Mapping predicted by RDT.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "uspto3k_1",
          "ground_truth": "[CH2:2]([CH3:1])[N:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[CH3:13][S:14]([CH3:15])=[O:16].[CH3:8][CH2:9][O:10][CH2:11][CH3:12].[Cl:17][CH2:18][Cl:19].[O-:26][N+:25]([c:27]1[cH:28][c:29]([CH2:30][OH:31])[cH:32][cH:33][c:34]1[F:35])=[O:24].[O:20]=[S:21](=[O:22])=[O:23].[cH:38]1[cH:37][cH:36][cH:41][cH:40][n:39]1\u003e\u003e[cH:32]1[c:2…",
          "reactions": "CCN(CC)CC.CCOCC.CS(C)=O.ClCCl.O=S(=O)=O.O=[N+]([O-])c1cc(CO)ccc1F.c1ccncc1\u003e\u003eO=Cc1ccc(F)c([N+](=O)[O-])c1",
          "rxn_mapper": "CCN(CC)CC.CCOCC.CS(C)=O.ClCCl.O=S(=O)=O.[O:10]=[N+:9]([O-:11])[c:8]1[cH:12][c:3]([CH2:2][OH:1])[cH:4][cH:5][c:6]1[F:7].c1ccncc1\u003e\u003e[O:1]=[CH:2][c:3]1[cH:4][cH:5][c:6]([F:7])[c:8]([N+:9](=[O:10])[O-:11])[cH:12]1",
          "graphormer": "[CH2:2]([CH3:1])[N:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[CH3:13][S:14]([CH3:15])=[O:16].[CH3:8][CH2:9][O:10][CH2:11][CH3:12].[Cl:17][CH2:18][Cl:19].[O-:26][N+:25]([c:27]1[cH:28][c:29]([CH2:30][OH:31])[cH:32][cH:33][c:34]1[F:35])=[O:24].[O:20]=[S:21](=[O:22])=[O:23].[cH:38]1[cH:37][cH:36][cH:41][cH:40][n:39]1\u003e\u003e[cH:32]1[c:2…",
          "local_mapper": "CCN(CC)CC.CCOCC.CS(C)=O.ClCCl.O=S(=O)=O.[O:10]=[N+:9]([O-:11])[c:8]1[cH:12][c:3]([CH2:2][OH:1])[cH:4][cH:5][c:6]1[F:7].c1ccncc1\u003e\u003e[O:1]=[CH:2][c:3]1[cH:4][cH:5][c:6]([F:7])[c:8]([N+:9](=[O:10])[O-:11])[cH:12]1",
          "rdt": "[O:1]=[N+:2]([O-:3])[c:4]1[cH:5][c:6]([cH:7][cH:8][c:9]1[F:10])[CH2:11][OH:12].[N:13]([CH2:14][CH3:15])([CH2:16][CH3:17])[CH2:18][CH3:19].[n:20]1[cH:21][cH:22][cH:23][cH:24][cH:25]1.[O:26]([CH2:27][CH3:28])[CH2:29][CH3:30].[O:31]=[SH3:32](=[O:33])=[O:34].[O:35]=[S:36]([CH3:37])[CH3:38].[Cl:39][CH2:40][Cl:41]\u003e\u003e[O-:3][N…",
          "original_id": "44925"
        },
        {
          "r_id": "uspto3k_2",
          "ground_truth": "[CH3:1][C:2]#[N:3].[cH:15]1[cH:14][c:13]([cH:18][cH:17][cH:16]1)[CH2:12][O:11][C:9](=[O:10])[N:8]2[CH2:19][C@H:20]([C@@H:6]([CH2:5][CH3:4])[CH2:7]2)[NH:21][c:22]3[c:46]4[cH:45][c:31]([cH:30][n:29]4[n:28][cH:27][c:23]3[C:24](=[O:26])[NH2:25])-[c:32]5[cH:44][n:43][c:35]([CH2:36][NH:37][C:38](=[O:39])[CH2:40][O:41][CH3:4…",
          "reactions": "CC#N.CC[C@H]1CN(C(=O)OCc2ccccc2)C[C@H]1Nc1c(C(N)=O)cnn2cc(-c3ccc(CNC(=O)COC)nc3)cc12\u003e\u003eCC[C@H]1CNC[C@H]1Nc1c(C(N)=O)cnn2cc(-c3ccc(CNC(=O)COC)nc3)cc12",
          "rxn_mapper": "CC#N.[CH3:1][CH2:2][C@H:3]1[CH2:4][N:5](C(=O)OCc2ccccc2)[CH2:6][C@H:7]1[NH:8][c:9]1[c:10]([C:11]([NH2:12])=[O:13])[cH:14][n:15][n:16]2[cH:17][c:18](-[c:19]3[cH:20][cH:21][c:22]([CH2:23][NH:24][C:25](=[O:26])[CH2:27][O:28][CH3:29])[n:30][cH:31]3)[cH:32][c:33]12\u003e\u003e[CH3:1][CH2:2][C@H:3]1[CH2:4][NH:5][CH2:6][C@H:7]1[NH:8][…",
          "graphormer": "[CH3:1][C:2]#[N:3].[cH:15]1[cH:14][c:13]([cH:18][cH:17][cH:16]1)[CH2:12][O:11][C:9](=[O:10])[N:8]1[CH2:19][C@H:20]([C@@H:6]([CH2:5][CH3:4])[CH2:7]1)[NH:21][c:22]1[c:46]2[cH:45][c:31]([cH:30][n:29]2[n:28][cH:27][c:23]1[C:24](=[O:26])[NH2:25])-[c:32]1[cH:44][n:43][c:35]([CH2:36][NH:37][C:38](=[O:39])[CH2:40][O:41][CH3:4…",
          "local_mapper": "CC#N.[CH3:1][CH2:2][C@H:3]1[CH2:4][N:5](C(=O)OCc2ccccc2)[CH2:6][C@H:7]1[NH:8][c:9]1[c:10]([C:11]([NH2:12])=[O:13])[cH:14][n:15][n:16]2[cH:17][c:18](-[c:19]3[cH:20][cH:21][c:22]([CH2:23][NH:24][C:25](=[O:26])[CH2:27][O:28][CH3:29])[n:30][cH:31]3)[cH:32][c:33]12\u003e\u003e[CH3:1][CH2:2][C@H:3]1[CH2:4][NH:5][CH2:6][C@H:7]1[NH:8][…",
          "rdt": "[O:1]=[C:2]([NH2:3])[c:4]1[cH:5][n:6][n:7]2[cH:8][c:9]([cH:10][c:11]2[c:12]1[NH:13][C@@H:14]3[CH2:15][N:16]([C:34](=[O:35])[O:36][CH2:37][c:38]4[cH:39][cH:40][cH:41][cH:42][cH:43]4)[CH2:17][C@@H:18]3[CH2:19][CH3:20])-[c:21]5[cH:22][n:23][c:24]([cH:25][cH:26]5)[CH2:27][NH:28][C:29](=[O:30])[CH2:31][O:32][CH3:33].[N:44]…",
          "original_id": "11629"
        },
        {
          "r_id": "uspto3k_3",
          "ground_truth": "[CH3:1][C:2]([CH3:3])=[O:4].[ClH:29].[OH2:30].[c:12]1([cH:19][c:20]([O:21][CH3:22])[c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[O:24][CH2:25][O:26][CH3:27])/[C:13](=[CH:15]/[C:16]([OH:18])=[O:17])/[CH3:14]\u003e\u003e[c:12]1([cH:19][c:20]([c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[OH:24])…",
          "reactions": "CC(C)=O.CCc1cccc2c(/C(C)=C/C(=O)O)cc(OC)c(OCOC)c12.Cl.O\u003e\u003eCCc1cccc2c(/C(C)=C/C(=O)O)cc(OC)c(O)c12",
          "rxn_mapper": "CC(C)=O.[CH3:1][CH2:2][c:3]1[cH:4][cH:5][cH:6][c:7]2[c:8](/[C:9]([CH3:10])=[CH:11]/[C:12](=[O:13])[OH:14])[cH:15][c:16]([O:17][CH3:18])[c:19]([O:20]COC)[c:21]12.Cl.O\u003e\u003e[CH3:1][CH2:2][c:3]1[cH:4][cH:5][cH:6][c:7]2[c:8](/[C:9]([CH3:10])=[CH:11]/[C:12](=[O:13])[OH:14])[cH:15][c:16]([O:17][CH3:18])[c:19]([OH:20])[c:21]12",
          "graphormer": "[CH3:1][C:2]([CH3:3])=[O:4].[ClH:29].[OH2:30].[c:12]1([cH:19][c:20]([O:21][CH3:22])[c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[O:24][CH2:25][O:26][CH3:27])/[C:13](=[CH:15]/[C:16]([OH:18])=[O:17])/[CH3:14]\u003e\u003e[c:12]1([cH:19][c:20]([c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[OH:24])…",
          "local_mapper": "CC(C)=O.[CH3:1][CH2:2][c:3]1[cH:4][cH:5][cH:6][c:7]2[c:8](/[C:9]([CH3:10])=[CH:11]/[C:12](=[O:13])[OH:14])[cH:15][c:16]([O:17][CH3:18])[c:19]([O:20]COC)[c:21]12.Cl.O\u003e\u003e[CH3:1][CH2:2][c:3]1[cH:4][cH:5][cH:6][c:7]2[c:8](/[C:9]([CH3:10])=[CH:11]/[C:12](=[O:13])[OH:14])[cH:15][c:16]([O:17][CH3:18])[c:19]([OH:20])[c:21]12",
          "rdt": "[O:1]=[C:2]([OH:3])\\[CH:4]=[C:5](\\[c:6]1[cH:7][c:8]([O:9][CH3:10])[c:11]([O:12][CH2:22][O:23][CH3:24])[c:13]2[c:14]1[cH:15][cH:16][cH:17][c:18]2[CH2:19][CH3:20])/[CH3:21].[O:25]=[C:26]([CH3:27])[CH3:28].[ClH:29].[OH2:30]\u003e\u003e[O:1]=[C:2]([OH:3])\\[CH:4]=[C:5](\\[c:6]1[cH:7][c:8]([O:9][CH3:10])[c:11]([OH:12])[c:13]2[c:14]1[c…",
          "original_id": "11437"
        },
        {
          "r_id": "uspto3k_4",
          "ground_truth": "[CH3:21][C:20]([CH3:22])([CH3:23])[O:19][C:17](=[O:18])[NH:16][CH2:15][c:14]1[cH:24][cH:25][c:11]([cH:12][cH:13]1)[CH2:10][NH:9][c:8]2[c:7]3[c:2]([n:3][cH:4][n:5][c:6]3[n:29]([O:30][CH2:31][c:32]4[cH:33][cH:34][cH:35][cH:36][cH:37]4)[c:27]([cH:26]2)=[O:28])[CH3:1].[Cl:40][CH:39]([Cl:41])[Cl:38].[Cl:42][CH2:43][Cl:44].…",
          "reactions": "Cc1ncnc2c1c(NCc1ccc(CNC(=O)OC(C)(C)C)cc1)cc(=O)n2OCc1ccccc1.ClC(Cl)Cl.ClCCl.O=C(O)C(F)(F)F.[Na+].[OH-]\u003e\u003eCc1ncnc2c1c(NCc1ccc(CN)cc1)cc(=O)n2OCc1ccccc1",
          "rxn_mapper": "[CH3:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[c:8]([NH:9][CH2:10][c:11]1[cH:12][cH:13][c:14]([CH2:15][NH:16]C(=O)OC(C)(C)C)[cH:17][cH:18]1)[cH:19][c:20](=[O:21])[n:22]2[O:23][CH2:24][c:25]1[cH:26][cH:27][cH:28][cH:29][cH:30]1.ClC(Cl)Cl.ClCCl.O=C(O)C(F)(F)F.[Na+].[OH-]\u003e\u003e[CH3:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[c:8]([NH:9]…",
          "graphormer": "[CH3:21][C:20]([CH3:22])([CH3:23])[O:19][C:17](=[O:18])[NH:16][CH2:15][c:14]1[cH:24][cH:25][c:11]([cH:12][cH:13]1)[CH2:10][NH:9][c:8]1[c:7]2[c:2]([n:3][cH:4][n:5][c:6]2[n:29]([O:30][CH2:31][c:32]2[cH:33][cH:34][cH:35][cH:36][cH:37]2)[c:27]([cH:26]1)=[O:28])[CH3:1].[Cl:40][CH:39]([Cl:41])[Cl:38].[Cl:42][CH2:43][Cl:44].…",
          "local_mapper": "[CH3:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[c:8]([NH:9][CH2:10][c:11]1[cH:18][cH:17][c:14]([CH2:15][NH:16]C(=O)OC(C)(C)C)[cH:13][cH:12]1)[cH:19][c:20](=[O:21])[n:22]2[O:23][CH2:24][c:25]1[cH:26][cH:27][cH:28][cH:29][cH:30]1.ClC(Cl)Cl.ClCCl.O=C(O)C(F)(F)F.[Na+].[OH-]\u003e\u003e[CH3:1][c:2]1[n:3][cH:4][n:5][c:6]2[c:7]1[c:8]([NH:9]…",
          "rdt": "[O:31]=[C:32]([O:33][C:34]([CH3:35])([CH3:36])[CH3:37])[NH:1][CH2:2][c:3]1[cH:4][cH:5][c:6]([cH:7][cH:8]1)[CH2:9][NH:10][c:11]2[cH:12][c:13](=[O:14])[n:15]([O:16][CH2:17][c:18]3[cH:19][cH:20][cH:21][cH:22][cH:23]3)[c:24]4[n:25][cH:26][n:27][c:28]([c:29]24)[CH3:30].[O:38]=[C:39]([OH:40])[C:41]([F:42])([F:43])[F:44].[Cl…",
          "original_id": "36797"
        },
        {
          "r_id": "uspto3k_5",
          "ground_truth": "[BH4-:17].[C:2](=[O:3])([c:4]1[cH:10][n:9][c:7]([Cl:8])[cH:6][cH:5]1)[CH3:1].[CH3:11][OH:12].[Na+:18].[Na+:19].[O-:15][C:14](=[O:13])[OH:16]\u003e\u003e[cH:5]1[c:4]([CH:2]([CH3:1])[OH:3])[cH:10][n:9][c:7]([Cl:8])[cH:6]1",
          "reactions": "CC(=O)c1ccc(Cl)nc1.CO.O=C([O-])O.[BH4-].[Na+].[Na+]\u003e\u003eCC(O)c1ccc(Cl)nc1",
          "rxn_mapper": "[CH3:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][c:7]([Cl:8])[n:9][cH:10]1.CO.O=C([O-])O.[BH4-].[Na+].[Na+]\u003e\u003e[CH3:1][CH:2]([OH:3])[c:4]1[cH:5][cH:6][c:7]([Cl:8])[n:9][cH:10]1",
          "graphormer": "[BH4-:17].[C:2](=[O:3])([c:4]1[cH:10][n:9][c:7]([Cl:8])[cH:6][cH:5]1)[CH3:1].[CH3:11][OH:12].[Na+:18].[Na+:19].[O-:15][C:14](=[O:13])[OH:16]\u003e\u003e[cH:5]1[c:4]([CH:2]([CH3:1])[OH:3])[cH:10][n:9][c:7]([Cl:8])[cH:6]1",
          "local_mapper": "[CH3:1][C:2](=[O:3])[c:4]1[cH:5][cH:6][c:7]([Cl:8])[n:9][cH:10]1.CO.O=C([O-])O.[BH4-].[Na+].[Na+]\u003e\u003e[CH3:1][CH:2]([OH:3])[c:4]1[cH:5][cH:6][c:7]([Cl:8])[n:9][cH:10]1",
          "rdt": "[O:1]=[C:2]([c:3]1[cH:4][n:5][c:6]([Cl:7])[cH:8][cH:9]1)[CH3:10].[O:11]=[C:12]([O-:13])[OH:14].[OH:15][CH3:16].[Na+:17].[Na+:18].[BH4-:19]\u003e\u003e[cH:8]1[cH:9][c:3]([cH:4][n:5][c:6]1[Cl:7])[CH:2]([OH:1])[CH3:10]",
          "original_id": "25803"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "ground_truth": 0,
        "reactions": 0,
        "rxn_mapper": 0,
        "graphormer": 0,
        "local_mapper": 0,
        "rdt": 0,
        "original_id": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 3000,
          "unique": 3000,
          "top": [
            {
              "value": "[CH2:2]([CH3:1])[N:3]([CH2:4][CH3:5])[CH2:6][CH3:7].[CH3:13][S:14]([CH3:15])=[O:16].[CH3:8][CH2:9][O:10][CH2:11][CH3:12].[Cl:17][CH2:18][Cl:19].[O-:26][N+:25]([c:27]1[cH:28][c:29]([CH2:30][OH:31])[cH:32][cH:33][c:34]1[F:35])=[O:24].[O:20]=[S:21](=[O:22])=[O:23].[cH:38]1[cH:37][cH:36][cH:41][cH:40][n:39]1\u003e\u003e[cH:32]1[c:29]([cH:28][c:27]([c:34]([F:35])[cH:33]1)[N+:25]([O-:26])=[O:24])[CH:30]=[O:31]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]#[N:3].[cH:15]1[cH:14][c:13]([cH:18][cH:17][cH:16]1)[CH2:12][O:11][C:9](=[O:10])[N:8]2[CH2:19][C@H:20]([C@@H:6]([CH2:5][CH3:4])[CH2:7]2)[NH:21][c:22]3[c:46]4[cH:45][c:31]([cH:30][n:29]4[n:28][cH:27][c:23]3[C:24](=[O:26])[NH2:25])-[c:32]5[cH:44][n:43][c:35]([CH2:36][NH:37][C:38](=[O:39])[CH2:40][O:41][CH3:42])[cH:34][cH:33]5\u003e\u003e[c:46]12[cH:45][c:31]([cH:30][n:29]1[n:28][cH:27][c:23]([C:24](=[O:26])[NH2:25])[c:22]2[NH:21][C@@H:20]3[CH2:19][NH:8][CH2:7][C@@H:6]3[CH2:5][CH3:4])-[c:32]4[cH:44][n:43][c:35]([cH:34][cH:33]4)[CH2:36][NH:37][C:38]([CH2:40][O:41][CH3:42])=[O:39]",
              "count": 1
            },
            {
              "value": "[CH3:1][C:2]([CH3:3])=[O:4].[ClH:29].[OH2:30].[c:12]1([cH:19][c:20]([O:21][CH3:22])[c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[O:24][CH2:25][O:26][CH3:27])/[C:13](=[CH:15]/[C:16]([OH:18])=[O:17])/[CH3:14]\u003e\u003e[c:12]1([cH:19][c:20]([c:23]([c:28]2[c:7]([cH:8][cH:9][cH:10][c:11]12)[CH2:6][CH3:5])[OH:24])[O:21][CH3:22])/[C:13](=[CH:15]/[C:16]([OH:18])=[O:17])/[CH3:14]",
              "count": 1
            },
            {
              "value": "[CH3:21][C:20]([CH3:22])([CH3:23])[O:19][C:17](=[O:18])[NH:16][CH2:15][c:14]1[cH:24][cH:25][c:11]([cH:12][cH:13]1)[CH2:10][NH:9][c:8]2[c:7]3[c:2]([n:3][cH:4][n:5][c:6]3[n:29]([O:30][CH2:31][c:32]4[cH:33][cH:34][cH:35][cH:36][cH:37]4)[c:27]([cH:26]2)=[O:28])[CH3:1].[Cl:40][CH:39]([Cl:41])[Cl:38].[Cl:42][CH2:43][Cl:44].[F:49][C:48]([F:50])([F:51])[C:46]([OH:47])=[O:45].[Na+:52].[OH-:53]\u003e\u003e[cH:13]1[cH:12][c:11]([cH:25][cH:24][c:14]1[CH2:15][NH2:16])[CH2:10][NH:9][c:8]2[cH:26][c:27](=[O:28])[n:29]([O:30][CH2:31][c:32]3[cH:33][cH:34][cH:35][cH:36][cH:37]3)[c:6]4[n:5][cH:4][n:3][c:2]([CH3:1])[c:7]24",
              "count": 1
            },
            {
              "value": "[BH4-:17].[C:2](=[O:3])([c:4]1[cH:10][n:9][c:7]([Cl:8])[cH:6][cH:5]1)[CH3:1].[CH3:11][OH:12].[Na+:18].[Na+:19].[O-:15][C:14](=[O:13])[OH:16]\u003e\u003e[cH:5]1[c:4]([CH:2]([CH3:1])[OH:3])[cH:10][n:9][c:7]([Cl:8])[cH:6]1",
              "count": 1
            },
            {
              "value": "[Br:73][c:72]1[cH:74][c:67]([cH:68][n:69][c:70]1[NH2:71])[CH3:66].[CH3:1][C:2]([O-:4])=[O:3].[CH3:5][C:6]([O-:8])=[O:7].[Cs+:80].[Cs+:81].[O-:78][C:77]([O-:79])=[O:76].[OH2:75].[Pd+2:82].[cH:19]1[cH:20][cH:21][cH:22][cH:23][c:18]1[P:17]([c:24]2[cH:29][cH:28][cH:27][cH:26][cH:25]2)[c:16]3[c:30]4[c:12]([cH:13][cH:14][cH:15]3)[C:10]([CH3:9])([CH3:11])[c:50]5[cH:49][cH:48][cH:47][c:33]([c:32]5[O:31]4)[P:34]([c:35]6[cH:40][cH:39][cH:38][cH:37][cH:36]6)[c:41]7[cH:42][cH:43][cH:44][cH:45][cH:46]7.[cH:53]1[cH:54][cH:55][cH:56][cH:57][c:52]1[CH3:51].[cH:63]1[c:64]([I:65])[c:59]([CH3:58])[cH:60][cH:61][cH:62]1\u003e\u003e[c:67]1([CH3:66])[cH:68][n:69][c:70]([NH:71][c:64]2[cH:63][cH:62][cH:61][cH:60][c:59]2[CH3:58])[c:72]([Br:73])[cH:74]1",
              "count": 1
            },
            {
              "value": "[CH2:4]([n:5]1[cH:6][n:7][c:8]2[c:14]1[n:13][cH:12][n:11][c:9]2[Cl:10])[CH:2]([CH3:1])[OH:3].[Cl-:16].[NH3:15].[NH4+:17]\u003e\u003e[CH2:4]([n:5]1[cH:6][n:7][c:8]2[c:9]([NH2:15])[n:11][cH:12][n:13][c:14]12)[CH:2]([CH3:1])[OH:3]",
              "count": 1
            },
            {
              "value": "[CH2:1]1[CH2:2][CH2:3][O:4][CH2:5]1.[OH:27][NH2:26].[cH:17]1[cH:16][c:15]([cH:21][cH:20][c:18]1[F:19])[CH2:14][c:13]2[cH:12][n:11][c:10]([c:24]([OH:25])[c:22]2[CH3:23])[C:8](=[O:9])[O:7][CH3:6]\u003e\u003e[cH:17]1[cH:16][c:15]([cH:21][cH:20][c:18]1[F:19])[CH2:14][c:13]2[c:22]([c:24]([c:10]([n:11][cH:12]2)[C:8](=[O:9])[NH:26][OH:27])[OH:25])[CH3:23]",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "reactions",
      "reaction_text": "CCN(CC)CC.CCOCC.CS(C)=O.ClCCl.O=S(=O)=O.O=[N+]([O-])c1cc(CO)ccc1F.c1ccncc1\u003e\u003eO=Cc1ccc(F)c([N+](=O)[O-])c1",
      "depiction": "_static/catalog-reactions/aam-uspto_3k.svg"
    },
    {
      "id": "classification/ecreact",
      "task": "classification",
      "name": "ecreact",
      "title": "ECReact classification",
      "description": "Enzyme Commission hierarchy classification benchmark.",
      "benchmark_role": "Predict hierarchical enzyme classes from reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "zeng2025claire"
      ],
      "targets": [
        "ec1",
        "ec2",
        "ec3"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": false,
      "rows": 185734,
      "size": 2874798,
      "sha256": "c730e5bd196dc69b5ebc421cce37010162f7e129f149b28196f0069ee242bdcd",
      "columns": [
        "r_id",
        "rxn",
        "ec1",
        "ec2",
        "ec3",
        "split",
        "orig_index"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ec1": {
          "role": "target",
          "description": "First Enzyme Commission hierarchy level.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ec2": {
          "role": "target",
          "description": "Second Enzyme Commission hierarchy level.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ec3": {
          "role": "target",
          "description": "Third Enzyme Commission hierarchy level.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "orig_index": {
          "role": "source_identifier",
          "description": "Row index in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "ecreact_1",
          "rxn": "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.C/C(C=O)=C\\CC/C(C)=C/C=O.O.[H+]\u003e\u003eCOC(=O)CCCCCCCC=O",
          "ec1": "0",
          "ec2": "0",
          "ec3": "0",
          "split": "train",
          "orig_index": "0"
        },
        {
          "r_id": "ecreact_2",
          "rxn": "C/C(C=O)=C\\CC/C(C)=C/C=O.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.[H+].O\u003e\u003eCOC(=O)CCCCCCCC=O",
          "ec1": "0",
          "ec2": "0",
          "ec3": "0",
          "split": "train",
          "orig_index": "1"
        },
        {
          "r_id": "ecreact_3",
          "rxn": "C/C(C=O)=C\\CC/C(C)=C/C=O.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.[H+].O\u003e\u003eCOC(=O)CCCCCCCC=O",
          "ec1": "0",
          "ec2": "0",
          "ec3": "0",
          "split": "train",
          "orig_index": "2"
        },
        {
          "r_id": "ecreact_4",
          "rxn": "[H+].O.C/C(C=O)=C\\CC/C(C)=C/C=O.NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1\u003e\u003eCOC(=O)CCCCCCCC=O",
          "ec1": "0",
          "ec2": "0",
          "ec3": "0",
          "split": "train",
          "orig_index": "3"
        },
        {
          "r_id": "ecreact_5",
          "rxn": "O.[H+].NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.C/C(C=O)=C\\CC/C(C)=C/C=O\u003e\u003eCOC(=O)CCCCCCCC=O",
          "ec1": "0",
          "ec2": "0",
          "ec3": "0",
          "split": "train",
          "orig_index": "4"
        }
      ],
      "split_counts": {
        "test": 18816,
        "train": 166918
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ec1": 0,
        "ec2": 0,
        "ec3": 0,
        "split": 0,
        "orig_index": 0
      },
      "target_summaries": {
        "ec1": {
          "kind": "numeric",
          "count": 185734,
          "min": 0.0,
          "max": 7.0,
          "mean": 1.0542711619843432
        },
        "ec2": {
          "kind": "numeric",
          "count": 185734,
          "min": 0.0,
          "max": 62.0,
          "mean": 12.567311316183359
        },
        "ec3": {
          "kind": "numeric",
          "count": 185734,
          "min": 0.0,
          "max": 175.0,
          "mean": 47.3262192167293
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)([O-])OP(=O)([O-])OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1.C/C(C=O)=C\\CC/C(C)=C/C=O.O.[H+]\u003e\u003eCOC(=O)CCCCCCCC=O",
      "depiction": "_static/catalog-reactions/classification-ecreact.svg"
    },
    {
      "id": "classification/ehreact_activity",
      "task": "classification",
      "name": "ehreact_activity",
      "title": "EHreact reaction activity",
      "description": "Long-form binary reaction-assay activity labels from nine EHreact manuscript systems.",
      "benchmark_role": "Predict whether a mapped reaction is active for an assay or enzyme label.",
      "license": "BSD-3-Clause",
      "license_spdx": "BSD-3-Clause",
      "license_url": "https://spdx.org/licenses/BSD-3-Clause.html",
      "redistribution_partition": "main",
      "citations": [
        "heid2021ehreact"
      ],
      "targets": [
        "activity"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 1943,
      "size": 86714,
      "sha256": "eb38c0a10358fff35a616c6ae4255efd2a6bb00b8f02cc6e2dde00943fba8192",
      "columns": [
        "r_id",
        "reaction_r_id",
        "ground_truth",
        "rxn",
        "original_id",
        "system",
        "input",
        "input_type",
        "assay",
        "activity",
        "mapping_curated",
        "validated"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_r_id": {
          "role": "identifier",
          "description": "Identifier of the corresponding reaction-level record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "original_id": {
          "role": "source_identifier",
          "description": "Identifier in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "system": {
          "role": "partition",
          "description": "EHreact enzyme or reaction system.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "input": {
          "role": "feature",
          "description": "Upstream query substrate or product representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "input_type": {
          "role": "provenance",
          "description": "Whether the upstream query represents a substrate or product.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "assay": {
          "role": "target",
          "description": "Upstream assay or enzyme label.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "activity": {
          "role": "target",
          "description": "Binary reaction-assay activity label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "mapping_curated": {
          "role": "provenance",
          "description": "Dataset-level indicator that the atom mapping underwent upstream manual curation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "validated": {
          "role": "provenance",
          "description": "Row-level independent-validation status when provided by the upstream source.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "0",
          "reaction_r_id": "0",
          "ground_truth": "[At:10][H:20].[H+:19].[c:1]1([H:21])[c:3]([C:4](=[O:5])[C:7]([H:24])([H:25])[H:26])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]\u003e\u003e[At+:10].[c:1]1([H:21])[c:3]([C:4]([O:5][H:19])([C:7]([H:24])([H:25])[H:26])[H:20])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]",
          "rxn": "CC(=O)c1ccccc1.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1.[At+]",
          "original_id": "0",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC=CC=C1C(C)=O",
          "input_type": "substrate",
          "assay": "E-1",
          "activity": "0",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "1",
          "reaction_r_id": "0",
          "ground_truth": "[At:10][H:20].[H+:19].[c:1]1([H:21])[c:3]([C:4](=[O:5])[C:7]([H:24])([H:25])[H:26])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]\u003e\u003e[At+:10].[c:1]1([H:21])[c:3]([C:4]([O:5][H:19])([C:7]([H:24])([H:25])[H:26])[H:20])[c:2]([H:22])[c:9]([H:28])[c:8]([H:27])[c:6]1[H:23]",
          "rxn": "CC(=O)c1ccccc1.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1.[At+]",
          "original_id": "0",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC=CC=C1C(C)=O",
          "input_type": "substrate",
          "assay": "E-2",
          "activity": "0",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "2",
          "reaction_r_id": "1",
          "ground_truth": "[At:11][H:20].[H+:19].[O:1]=[C:10]([C:5]([H:22])([H:23])[H:24])[c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27]\u003e\u003e[At+:11].[O:1]([C:10]([C:5]([H:22])([H:23])[H:24])([c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27])[H:20])[H:19]",
          "rxn": "CC(=O)c1ccc(F)cc1.[AtH].[H+]\u003e\u003eCC(O)c1ccc(F)cc1.[At+]",
          "original_id": "1",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC(=CC=C1C(C)=O)F",
          "input_type": "substrate",
          "assay": "E-1",
          "activity": "0",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "3",
          "reaction_r_id": "1",
          "ground_truth": "[At:11][H:20].[H+:19].[O:1]=[C:10]([C:5]([H:22])([H:23])[H:24])[c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27]\u003e\u003e[At+:11].[O:1]([C:10]([C:5]([H:22])([H:23])[H:24])([c:8]1[c:7]([H:26])[c:6]([H:25])[c:3]([F:4])[c:2]([H:21])[c:9]1[H:27])[H:20])[H:19]",
          "rxn": "CC(=O)c1ccc(F)cc1.[AtH].[H+]\u003e\u003eCC(O)c1ccc(F)cc1.[At+]",
          "original_id": "1",
          "system": "alcoholdehydrogenase",
          "input": "C1=CC(=CC=C1C(C)=O)F",
          "input_type": "substrate",
          "assay": "E-2",
          "activity": "1",
          "mapping_curated": "True",
          "validated": ""
        },
        {
          "r_id": "4",
          "reaction_r_id": "2",
          "ground_truth": "[At:11][H:20].[H+:19].[c:1]1([C:5](=[O:7])[C:8]([H:23])([H:24])[H:25])[c:2]([H:21])[c:3]([Br:4])[c:6]([H:22])[c:9]([H:26])[c:10]1[H:27]\u003e\u003e[At+:11].[c:1]1([C:5]([O:7][H:19])([C:8]([H:23])([H:24])[H:25])[H:20])[c:2]([H:21])[c:3]([Br:4])[c:6]([H:22])[c:9]([H:26])[c:10]1[H:27]",
          "rxn": "CC(=O)c1cccc(Br)c1.[AtH].[H+]\u003e\u003eCC(O)c1cccc(Br)c1.[At+]",
          "original_id": "2",
          "system": "alcoholdehydrogenase",
          "input": "C1=C(C=CC=C1C(C)=O)Br",
          "input_type": "substrate",
          "assay": "E-1",
          "activity": "0",
          "mapping_curated": "True",
          "validated": ""
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "reaction_r_id": 0,
        "ground_truth": 0,
        "rxn": 0,
        "original_id": 0,
        "system": 0,
        "input": 0,
        "input_type": 0,
        "assay": 0,
        "activity": 0,
        "mapping_curated": 0,
        "validated": 1943
      },
      "target_summaries": {
        "activity": {
          "kind": "numeric",
          "count": 1943,
          "min": 0.0,
          "max": 1.0,
          "mean": 0.1564590838908904
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CC(=O)c1ccccc1.[AtH].[H+]\u003e\u003eCC(O)c1ccccc1.[At+]",
      "depiction": "_static/catalog-reactions/classification-ehreact_activity.svg"
    },
    {
      "id": "classification/schneider_b",
      "task": "classification",
      "name": "schneider_b",
      "title": "Schneider balanced classification",
      "description": "Balanced Schneider reaction-class benchmark.",
      "benchmark_role": "Predict reaction class from balanced reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "schneider2015development",
        "vannguyen2025syncat"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 50000,
      "size": 1737472,
      "sha256": "72c6560f458c3777f1e0f1e73c3a35ac7974cc4a49e3ae6441421d4e91bf86b2",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "sch_1",
          "rxn": "C1CCCCC1.CCO.CS(=O)(=O)N1CCN(Cc2ccccc2)CC1.[OH-].[OH-].[Pd+2].O\u003e\u003eCS(=O)(=O)N1CCNCC1.C1CCCCC1.CCO.OCc1ccccc1.[OH-].[OH-].[Pd+2]",
          "label": "35",
          "split": "test"
        },
        {
          "r_id": "sch_2",
          "rxn": "CCOC(C)=O.Cc1cc([N+](=O)[O-])ccc1NC(=O)c1ccccc1.Cl[Sn]Cl.O.O.O=C([O-])O.[Na+]\u003e\u003eCc1cc(N)ccc1NC(=O)c1ccccc1",
          "label": "41",
          "split": "test"
        },
        {
          "r_id": "sch_3",
          "rxn": "COc1ccc(-c2coc3ccc(-c4nnc(S)o4)cc23)cc1.COc1ccc(CCl)cc1F\u003e\u003eCOc1ccc(-c2coc3ccc(-c4nnc(SCc5ccc(OC)c(F)c5)o4)cc23)cc1.Cl",
          "label": "13",
          "split": "test"
        },
        {
          "r_id": "sch_4",
          "rxn": "CCS(=O)(=O)Cl.CN(C(=O)N(C)[C@@H]1CN(C(=O)C2CCNCC2)C[C@H]1c1ccc(F)cc1)c1cc(C(F)(F)F)cc(C(F)(F)F)c1.Cl\u003e\u003eCCS(=O)(=O)N1CCC(C(=O)N2C[C@@H](c3ccc(F)cc3)[C@H](N(C)C(=O)N(C)c3cc(C(F)(F)F)cc(C(F)(F)F)c3)C2)CC1.Cl.Cl",
          "label": "22",
          "split": "train"
        },
        {
          "r_id": "sch_5",
          "rxn": "COc1ccc(OC)c(N)c1.Cc1cc(Cl)nc(-c2ccccn2)n1\u003e\u003eCOc1ccc(OC)c(Nc2cc(C)nc(-c3ccccn3)n2)c1.Cl",
          "label": "4",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 40000,
        "train": 10000
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 50000,
          "min": 0.0,
          "max": 49.0,
          "mean": 24.5
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "C1CCCCC1.CCO.CS(=O)(=O)N1CCN(Cc2ccccc2)CC1.[OH-].[OH-].[Pd+2].O\u003e\u003eCS(=O)(=O)N1CCNCC1.C1CCCCC1.CCO.OCc1ccccc1.[OH-].[OH-].[Pd+2]",
      "depiction": "_static/catalog-reactions/classification-schneider_b.svg"
    },
    {
      "id": "classification/schneider_u",
      "task": "classification",
      "name": "schneider_u",
      "title": "Schneider unbalanced classification",
      "description": "Unbalanced and product-focused Schneider reaction-class benchmark.",
      "benchmark_role": "Predict reaction class from unbalanced reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "schneider2015development"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 50000,
      "size": 1517500,
      "sha256": "fbd6e409459354ade4a6d15aeaf2206694f7df335a315384ca7dbcf06d2ee5b4",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "sch_1",
          "rxn": "C1CCCCC1.CCO.CS(=O)(=O)N1CCN(Cc2ccccc2)CC1.[OH-].[OH-].[Pd+2]\u003e\u003eCS(=O)(=O)N1CCNCC1",
          "label": "35",
          "split": "test"
        },
        {
          "r_id": "sch_2",
          "rxn": "CCOC(C)=O.Cc1cc([N+](=O)[O-])ccc1NC(=O)c1ccccc1.Cl[Sn]Cl.O.O.O=C([O-])O.[Na+]\u003e\u003eCc1cc(N)ccc1NC(=O)c1ccccc1",
          "label": "41",
          "split": "test"
        },
        {
          "r_id": "sch_3",
          "rxn": "COc1ccc(-c2coc3ccc(-c4nnc(S)o4)cc23)cc1.COc1ccc(CCl)cc1F\u003e\u003eCOc1ccc(-c2coc3ccc(-c4nnc(SCc5ccc(OC)c(F)c5)o4)cc23)cc1",
          "label": "13",
          "split": "test"
        },
        {
          "r_id": "sch_4",
          "rxn": "CCS(=O)(=O)Cl.CN(C(=O)N(C)[C@@H]1CN(C(=O)C2CCNCC2)C[C@H]1c1ccc(F)cc1)c1cc(C(F)(F)F)cc(C(F)(F)F)c1.Cl\u003e\u003eCCS(=O)(=O)N1CCC(C(=O)N2C[C@@H](c3ccc(F)cc3)[C@H](N(C)C(=O)N(C)c3cc(C(F)(F)F)cc(C(F)(F)F)c3)C2)CC1",
          "label": "22",
          "split": "train"
        },
        {
          "r_id": "sch_5",
          "rxn": "COc1ccc(OC)c(N)c1.Cc1cc(Cl)nc(-c2ccccn2)n1\u003e\u003eCOc1ccc(OC)c(Nc2cc(C)nc(-c3ccccn3)n2)c1",
          "label": "4",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 40000,
        "train": 10000
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 50000,
          "min": 0.0,
          "max": 49.0,
          "mean": 24.5
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "C1CCCCC1.CCO.CS(=O)(=O)N1CCN(Cc2ccccc2)CC1.[OH-].[OH-].[Pd+2]\u003e\u003eCS(=O)(=O)N1CCNCC1",
      "depiction": "_static/catalog-reactions/classification-schneider_u.svg"
    },
    {
      "id": "classification/syntemp",
      "task": "classification",
      "name": "syntemp",
      "title": "SynTemp hierarchical classification",
      "description": "Reaction-template benchmark with three hierarchical label levels.",
      "benchmark_role": "Predict hierarchical reaction-template labels.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "phan2025syntemp",
        "liu2017retrosynthetic"
      ],
      "targets": [
        "label_0",
        "label_1",
        "label_2"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 43441,
      "size": 1478384,
      "sha256": "5ace42ff5d956a4c5180ca854bbbd441bdbac5b71903a6bcd4684bb77320c1ed",
      "columns": [
        "orig_index",
        "r_id",
        "rxn",
        "label_0",
        "label_1",
        "label_2"
      ],
      "column_metadata": {
        "orig_index": {
          "role": "source_identifier",
          "description": "Row index in the upstream dataset.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label_0": {
          "role": "target",
          "description": "Top-level hierarchical template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label_1": {
          "role": "target",
          "description": "Second-level hierarchical template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label_2": {
          "role": "target",
          "description": "Third-level hierarchical template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "orig_index": "0",
          "r_id": "syntemp_R_0",
          "rxn": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1",
          "label_0": "0",
          "label_1": "0",
          "label_2": "0"
        },
        {
          "orig_index": "1",
          "r_id": "syntemp_R_1",
          "rxn": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO.O=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1",
          "label_0": "1",
          "label_1": "13",
          "label_2": "6"
        },
        {
          "orig_index": "2",
          "r_id": "syntemp_R_4",
          "rxn": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1.Cl",
          "label_0": "2",
          "label_1": "45",
          "label_2": "58"
        },
        {
          "orig_index": "3",
          "r_id": "syntemp_R_5",
          "rxn": "Cn1cnc(-c2cc(C#N)ccn2)c1Br.OB(O)c1ccc(-n2cccn2)cc1\u003e\u003eCn1cnc(-c2cc(C#N)ccn2)c1-c1ccc(-n2cccn2)cc1.OB(O)Br",
          "label_0": "3",
          "label_1": "90",
          "label_2": "679"
        },
        {
          "orig_index": "4",
          "r_id": "syntemp_R_6",
          "rxn": "CC1(C)OB(c2ccc(OCc3ccc4ccccc4n3)cc2)OC1(C)C.N#Cc1ccc(OC2CCCCO2)c(Br)c1\u003e\u003eCC1(C)OB(Br)OC1(C)C.N#Cc1ccc(OC2CCCCO2)c(-c2ccc(OCc3ccc4ccccc4n3)cc2)c1",
          "label_0": "3",
          "label_1": "91",
          "label_2": "679"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "orig_index": 0,
        "r_id": 0,
        "rxn": 0,
        "label_0": 0,
        "label_1": 0,
        "label_2": 0
      },
      "target_summaries": {
        "label_0": {
          "kind": "numeric",
          "count": 43441,
          "min": 0.0,
          "max": 142.0,
          "mean": 28.48283879284547
        },
        "label_1": {
          "kind": "numeric",
          "count": 43441,
          "min": 0.0,
          "max": 355.0,
          "mean": 150.30991459680948
        },
        "label_2": {
          "kind": "numeric",
          "count": 43441,
          "min": 0.0,
          "max": 679.0,
          "mean": 460.70159526714394
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1",
      "depiction": "_static/catalog-reactions/classification-syntemp.svg"
    },
    {
      "id": "classification/tpl_b",
      "task": "classification",
      "name": "tpl_b",
      "title": "Balanced template classification",
      "description": "Large balanced reaction-template classification benchmark.",
      "benchmark_role": "Predict template labels from balanced reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "vannguyen2025syncat",
        "schwaller2021mapping"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 445115,
      "size": 17266004,
      "sha256": "106cec5db1b37757483d7d99f2d9dde34e89315af54fdb9aa2e3cf0770fb4dbc",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "tpl_1",
          "rxn": "CC(C)O.COc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3C#N)c2c1.Cl.ClCCl.O.[Na]Cl.[N-]=[N+]=N.Br[Zn]Br\u003e\u003eCOc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3c3nn[nH]n3)c2c1.CC(C)O.Cl.ClCCl.O.[Na]Cl.Br[Zn]Br",
          "label": "366",
          "split": "test"
        },
        {
          "r_id": "tpl_2",
          "rxn": "CCCCSc1cc(C(=O)O)cc(S(N)(=O)=O)c1Cc1ccccc1.CCO.CO.NS(=O)(=O)c1cc(C(=O)O)cc(SCc2ccccc2)c1Cc1ccccc1.[O]\u003e\u003eCCOC(=O)c1cc(SCc2ccccc2)c(Cc2ccccc2)c(S(N)(=O)=O)c1.CCO.CO.NS(=O)(=O)c1cc(C(=O)O)cc(SCCO)c1Cc1ccccc1",
          "label": "47",
          "split": "test"
        },
        {
          "r_id": "tpl_3",
          "rxn": "CCCCCCCCCCCCCCCCCCOc1ccc(C(=O)C(=O)N(CC(=O)OCC)CC(=O)OCC)cc1.CO.O.O.O[Na]\u003e\u003eCCCCCCCCCCCCCCCCCCOc1ccc(C(=O)C(=O)N(CC(=O)O)CC(=O)O)cc1.CCO.CCO.CO.O[Na]",
          "label": "255",
          "split": "test"
        },
        {
          "r_id": "tpl_4",
          "rxn": "CC(C)(C)OC(=O)N1CCN(C(=O)C(F)(F)F)CC1.ClCCl.O=C(O)C(F)(F)F.O\u003e\u003eO=C(N1CCNCC1)C(F)(F)F.CC(C)(C)OC(=O)O.ClCCl.O=C(O)C(F)(F)F",
          "label": "575",
          "split": "test"
        },
        {
          "r_id": "tpl_5",
          "rxn": "CC1(C)CCCCC(C)(C)C1=O.CCOCC.O.O=S(=O)(O)O.[H][H].[LiH].[H-].[H-].[Al+3].[H-]\u003e\u003eCC1(C)CCCCC(C)(C)C1O.CCOCC.O.O=S(=O)(O)O.[LiH].[H-].[H-].[H-].[Al+3]",
          "label": "91",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 44511,
        "train": 400604
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 445115,
          "min": 0.0,
          "max": 999.0,
          "mean": 351.243476404974
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CC(C)O.COc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3C#N)c2c1.Cl.ClCCl.O.[Na]Cl.[N-]=[N+]=N.Br[Zn]Br\u003e\u003eCOc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3c3nn[nH]n3)c2c1.CC(C)O.Cl.ClCCl.O.[Na]Cl.Br[Zn]Br",
      "depiction": "_static/catalog-reactions/classification-tpl_b.svg"
    },
    {
      "id": "classification/tpl_u",
      "task": "classification",
      "name": "tpl_u",
      "title": "Unbalanced template classification",
      "description": "Large unbalanced and product-focused template classification benchmark.",
      "benchmark_role": "Predict template labels from unbalanced reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "schwaller2021mapping"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 445115,
      "size": 15207379,
      "sha256": "6b6a649e1cc13f17418a4ce3a8b63663a7f66c1777abfc66c16bce8e0efa2912",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "tpl_1",
          "rxn": "CC(C)O.COc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3C#N)c2c1.Cl.ClCCl.O.[Br-].[Br-].[N-]=[N+]=[N-].[Na+].[Zn+2]\u003e\u003eCOc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3c3nn[nH]n3)c2c1",
          "label": "366",
          "split": "test"
        },
        {
          "r_id": "tpl_2",
          "rxn": "CCCCSc1cc(C(=O)O)cc(S(N)(=O)=O)c1Cc1ccccc1.CCO.CO.NS(=O)(=O)c1cc(C(=O)O)cc(SCc2ccccc2)c1Cc1ccccc1\u003e\u003eCCOC(=O)c1cc(SCc2ccccc2)c(Cc2ccccc2)c(S(N)(=O)=O)c1",
          "label": "47",
          "split": "test"
        },
        {
          "r_id": "tpl_3",
          "rxn": "CCCCCCCCCCCCCCCCCCOc1ccc(C(=O)C(=O)N(CC(=O)OCC)CC(=O)OCC)cc1.CO.[Na+].[OH-]\u003e\u003eCCCCCCCCCCCCCCCCCCOc1ccc(C(=O)C(=O)N(CC(=O)O)CC(=O)O)cc1",
          "label": "255",
          "split": "test"
        },
        {
          "r_id": "tpl_4",
          "rxn": "CC(C)(C)OC(=O)N1CCN(C(=O)C(F)(F)F)CC1.ClCCl.O=C(O)C(F)(F)F\u003e\u003eO=C(N1CCNCC1)C(F)(F)F",
          "label": "575",
          "split": "test"
        },
        {
          "r_id": "tpl_5",
          "rxn": "CC1(C)CCCCC(C)(C)C1=O.CCOCC.O.O=S(=O)(O)O.[Al+3].[H-].[H-].[H-].[H-].[Li+]\u003e\u003eCC1(C)CCCCC(C)(C)C1O",
          "label": "91",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 44511,
        "train": 400604
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 445115,
          "min": 0.0,
          "max": 999.0,
          "mean": 351.243476404974
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CC(C)O.COc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3C#N)c2c1.Cl.ClCCl.O.[Br-].[Br-].[N-]=[N+]=[N-].[Na+].[Zn+2]\u003e\u003eCOc1ccc2nccc([C@@H](O)CC[C@@H]3CCN(C4CC(c5ccccc5)C4)C[C@@H]3c3nn[nH]n3)c2c1",
      "depiction": "_static/catalog-reactions/classification-tpl_u.svg"
    },
    {
      "id": "classification/uspto_50k_b",
      "task": "classification",
      "name": "uspto_50k_b",
      "title": "USPTO-50K balanced classification",
      "description": "Balanced USPTO-50K reaction-class benchmark.",
      "benchmark_role": "Predict reaction classes from balanced patent reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "vannguyen2025syncat",
        "liu2017retrosynthetic"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 50016,
      "size": 1474615,
      "sha256": "098f85a386e25742791e5b87b8be8a7a090e920b6eca5f2b85452aa913ddba51",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "USPTO_1",
          "rxn": "COC(=O)[C@H](CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)[C@H](CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1",
          "label": "5",
          "split": "train"
        },
        {
          "r_id": "USPTO_2",
          "rxn": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1.O",
          "label": "1",
          "split": "train"
        },
        {
          "r_id": "USPTO_3",
          "rxn": "CCNCC.Cc1nc(-c2ccc(C=O)cc2)sc1COc1ccc([C@H](CC(=O)N2C(=O)OC[C@@H]2Cc2ccccc2)c2ccon2)cc1.[H].[H]\u003e\u003eCCN(CC)Cc1ccc(-c2nc(C)c(COc3ccc([C@H](CC(=O)N4C(=O)OC[C@@H]4Cc4ccccc4)c4ccon4)cc3)s2)cc1.O",
          "label": "0",
          "split": "train"
        },
        {
          "r_id": "USPTO_4",
          "rxn": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CNC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O=C(CF)CF.[H].[H]\u003e\u003eCC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CN(C(CF)CF)C5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O",
          "label": "0",
          "split": "train"
        },
        {
          "r_id": "USPTO_5",
          "rxn": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1.[H+].[Cl-]",
          "label": "1",
          "split": "train"
        }
      ],
      "split_counts": {
        "test": 5002,
        "train": 45014
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 50016,
          "min": 0.0,
          "max": 9.0,
          "mean": 2.3976927383237365
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "COC(=O)[C@H](CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)[C@H](CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1",
      "depiction": "_static/catalog-reactions/classification-uspto_50k_b.svg"
    },
    {
      "id": "classification/uspto_50k_u",
      "task": "classification",
      "name": "uspto_50k_u",
      "title": "USPTO-50K unbalanced classification",
      "description": "Unbalanced and product-focused USPTO-50K classification benchmark.",
      "benchmark_role": "Predict reaction classes from unbalanced patent reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "liu2017retrosynthetic"
      ],
      "targets": [
        "label"
      ],
      "split_values": [
        "train",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 50016,
      "size": 1398804,
      "sha256": "355d38f0ef86b6546bfd24bbee97ebfe09d16c9ffed8b13282dc336734421fdb",
      "columns": [
        "r_id",
        "rxn",
        "label",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label": {
          "role": "target",
          "description": "Reaction class or template label.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "USPTO_1",
          "rxn": "COC(=O)[C@H](CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O\u003e\u003eCOC(=O)[C@H](CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O",
          "label": "5",
          "split": "train"
        },
        {
          "r_id": "USPTO_2",
          "rxn": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1",
          "label": "1",
          "split": "train"
        },
        {
          "r_id": "USPTO_3",
          "rxn": "CCNCC.Cc1nc(-c2ccc(C=O)cc2)sc1COc1ccc([C@H](CC(=O)N2C(=O)OC[C@@H]2Cc2ccccc2)c2ccon2)cc1\u003e\u003eCCN(CC)Cc1ccc(-c2nc(C)c(COc3ccc([C@H](CC(=O)N4C(=O)OC[C@@H]4Cc4ccccc4)c4ccon4)cc3)s2)cc1",
          "label": "0",
          "split": "train"
        },
        {
          "r_id": "USPTO_4",
          "rxn": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CNC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O=C(CF)CF\u003e\u003eCC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CN(C(CF)CF)C5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1",
          "label": "0",
          "split": "train"
        },
        {
          "r_id": "USPTO_5",
          "rxn": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1",
          "label": "1",
          "split": "train"
        }
      ],
      "split_counts": {
        "test": 5002,
        "train": 45014
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "label": 0,
        "split": 0
      },
      "target_summaries": {
        "label": {
          "kind": "numeric",
          "count": 50016,
          "min": 0.0,
          "max": 9.0,
          "mean": 2.3976927383237365
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "COC(=O)[C@H](CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O\u003e\u003eCOC(=O)[C@H](CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O",
      "depiction": "_static/catalog-reactions/classification-uspto_50k_u.svg"
    },
    {
      "id": "condition/orderly_condition",
      "task": "condition",
      "name": "orderly_condition",
      "split_column": "upstream_split",
      "split_status": "published",
      "split_values": [
        "train",
        "test"
      ],
      "title": "ORDerly condition-prediction benchmark",
      "description": "ORDerly-condition v4 train and test records normalized without reclassifying the three generic agent slots.",
      "benchmark_role": "Predict solvent and generic-agent sets from reactants and desired products, with optional temperature and time targets and retained upstream splits.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "wigh2024orderly"
      ],
      "targets": [
        "agents",
        "solvents",
        "temperature_c",
        "time_hours"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 691105,
      "size": 398940745,
      "sha256": "789e1c41f6dcc00cff2600aa21d034db327428b2df29427721f2ba103ca91e57",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "reactants",
        "products",
        "agents",
        "reagents",
        "catalysts",
        "ligands",
        "bases",
        "additives",
        "agent_1",
        "agent_2",
        "agent_3",
        "solvents",
        "solvent_1",
        "solvent_2",
        "temperature_c",
        "temperature_plausible",
        "time_hours",
        "pressure_bar",
        "atmosphere",
        "stirring",
        "flow",
        "photochemistry",
        "electrochemistry",
        "reported_yield",
        "yield_valid_0_100",
        "condition_completeness",
        "condition_mask_json",
        "conditions_json",
        "action_sequence",
        "action_score",
        "procedure_details",
        "date_of_experiment",
        "grant_date",
        "source_dataset_id",
        "upstream_split",
        "synrxn_split",
        "source",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "condition_group",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "agents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of generic ORDerly agent molecules; no catalyst or reagent subclass is inferred.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "catalysts": {
          "role": "target",
          "description": "Order-invariant dot-separated set of explicitly annotated catalyst molecules.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "ligands": {
          "role": "target",
          "description": "Order-invariant dot-separated set of explicitly annotated ligand molecules.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "bases": {
          "role": "target",
          "description": "Order-invariant dot-separated set of explicitly annotated base molecules.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "additives": {
          "role": "target",
          "description": "Order-invariant dot-separated set of explicitly annotated additive molecules.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "agent_1": {
          "role": "target",
          "description": "First generic agent slot retained from ORDerly.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "agent_2": {
          "role": "target",
          "description": "Second generic agent slot retained from ORDerly when present.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "agent_3": {
          "role": "target",
          "description": "Third generic agent slot retained from ORDerly when present.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of solvent molecules.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent_1": {
          "role": "target",
          "description": "First solvent slot retained from ORDerly.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent_2": {
          "role": "target",
          "description": "Second solvent slot retained from ORDerly when present.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "number",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_plausible": {
          "role": "quality",
          "description": "Whether a reported temperature is within the documented pilot range of -196 to 500 degrees Celsius.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "number",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "pressure_bar": {
          "role": "target",
          "description": "Reported reaction pressure converted to bar when the source unit is supported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "atmosphere": {
          "role": "target",
          "description": "Reported reaction atmosphere.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "stirring": {
          "role": "target",
          "description": "Reported stirring mode.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "flow": {
          "role": "target",
          "description": "Reported flow-reactor mode.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "photochemistry": {
          "role": "target",
          "description": "Reported illumination mode for photochemical reactions.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "electrochemistry": {
          "role": "target",
          "description": "Indicator that structured electrochemical conditions were reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reported_yield": {
          "role": "context",
          "description": "Optional upstream yield retained as context without clipping or treating it as the condition benchmark target.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "yield_valid_0_100": {
          "role": "quality",
          "description": "Whether the optional upstream yield lies in the inclusive 0 to 100 range.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "condition_completeness": {
          "role": "quality",
          "description": "Fraction of declared reagent, solvent, temperature, and time slots that are populated.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "condition_mask_json": {
          "role": "quality",
          "description": "JSON presence mask distinguishing populated from missing condition slots.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "action_sequence": {
          "role": "target",
          "description": "Structured experimental action sequence for procedure prediction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "action_score": {
          "role": "quality",
          "description": "Upstream confidence score for a machine-extracted experimental action sequence.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "procedure_details": {
          "role": "provenance",
          "description": "Upstream reaction procedure text.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "date_of_experiment": {
          "role": "provenance",
          "description": "Upstream experiment date when supplied.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "grant_date": {
          "role": "partition",
          "description": "Patent grant date retained for temporal splitting.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_dataset_id": {
          "role": "provenance",
          "description": "ORD dataset identifier from which the ORDerly row was extracted.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "synrxn_split": {
          "role": "partition",
          "description": "Deterministic SynRXN split grouped by normalized chemical transformation; distinct from any upstream split.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "source": {
          "role": "provenance",
          "description": "Upstream source or subset marker.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "condition_group": {
          "role": "partition",
          "description": "Grouping key for reagent, solvent, temperature, and time contexts.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "orderly_condition:668036",
          "dataset": "orderly_condition",
          "source_record_id": "668036",
          "source_index": "0",
          "raw_reaction_smiles": "C1(P(C2C=CC=CC=2)C2C=CC=CC=2)C=CC=CC=1.BrN1C(=O)CCC1=O.[Cl:28][C:29]1[CH:37]=[C:36]2[C:32]([C:33]([C:41]([OH:43])=O)=[CH:34][N:35]2[CH:38]([CH3:40])[CH3:39])=[CH:31][CH:30]=1.[NH2:44][C:45]1[S:46][CH:47]=[CH:48][N:49]=1\u003eC(Cl)Cl\u003e[S:46]1[CH:47]=[CH:48][N:49]=[C:45]1[NH:44][C:41]([C:33]1[C:32]2[C:36](=[CH:37][C:29]([Cl:2…",
          "reaction_smiles": "CC(C)n1cc(C(=O)O)c2ccc(Cl)cc21.Nc1nccs1\u003eClCCl.O=C1CCC(=O)N1Br.c1ccc(P(c2ccccc2)c2ccccc2)cc1\u003eCC(C)n1cc(C(=O)Nc2nccs2)c2ccc(Cl)cc21",
          "canonical_reaction_smiles": "CC(C)n1cc(C(=O)O)c2ccc(Cl)cc21.Nc1nccs1\u003e\u003eCC(C)n1cc(C(=O)Nc2nccs2)c2ccc(Cl)cc21",
          "reactants": "CC(C)n1cc(C(=O)O)c2ccc(Cl)cc21.Nc1nccs1",
          "products": "CC(C)n1cc(C(=O)Nc2nccs2)c2ccc(Cl)cc21",
          "agents": "O=C1CCC(=O)N1Br.c1ccc(P(c2ccccc2)c2ccccc2)cc1",
          "reagents": "",
          "catalysts": "",
          "ligands": "",
          "bases": "",
          "additives": "",
          "agent_1": "O=C1CCC(=O)N1Br",
          "agent_2": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
          "agent_3": "",
          "solvents": "ClCCl",
          "solvent_1": "ClCCl",
          "solvent_2": "",
          "temperature_c": "0",
          "temperature_plausible": "true",
          "time_hours": "0.25",
          "pressure_bar": "",
          "atmosphere": "",
          "stirring": "",
          "flow": "",
          "photochemistry": "",
          "electrochemistry": "",
          "reported_yield": "36.6",
          "yield_valid_0_100": "true",
          "condition_completeness": "0.714286",
          "condition_mask_json": "{\"agent_1\":true,\"agent_2\":true,\"agent_3\":false,\"solvent_1\":true,\"solvent_2\":false,\"temperature_c\":true,\"time_hours\":true}",
          "conditions_json": "",
          "action_sequence": "",
          "action_score": "",
          "procedure_details": "A solution of triphenylphosphine (179 mg, 0.68 mmol) in methylene chloride (3 mL) cooled to 0° C. was treated with N-bromosuccinimide (122 mg, 0.68 mmol). This solution was stirred at 0° C. for 15 min. At this time, the reaction was treated with 6-chloro-1-isopropyl-1H-indole-3-carboxylic acid (125 mg, 0.53 mmol). Thi…",
          "date_of_experiment": "",
          "grant_date": "2005-01-01",
          "source_dataset_id": "ord_dataset-c5ee194443334d3e92aff17e46e33bd1",
          "upstream_split": "train",
          "synrxn_split": "",
          "source": "ORDerly-condition v4",
          "citation": "10.1021/acs.jcim.4c00292",
          "license_spdx": "CC-BY-4.0",
          "license_url": "https://creativecommons.org/licenses/by/4.0/",
          "provenance": "10.6084/m9.figshare.23298467.v4; orderly_condition_train.parquet",
          "duplicate_group": "experiment:9443d1ecc8a5fb3d29710cea2ffe1ec2c413debfe8e38aaf9d7d6228ce80d46b",
          "chemical_split_group": "reaction:8efc824e54968f29cba51f050e38bfa319e40fe59d10b3fe062fe1abf5443bc6",
          "condition_group": "condition:0e6d8dec2191af575aa08504d7b2c7f68cbb95e8ae6f4050a7dcc68c8aa92067",
          "source_metadata_json": "{\"extracted_from_file\":\"ord_dataset-c5ee194443334d3e92aff17e46e33bd1\",\"is_mapped\":\"True\"}"
        },
        {
          "sample_id": "orderly_condition:467896",
          "dataset": "orderly_condition",
          "source_record_id": "467896",
          "source_index": "1",
          "raw_reaction_smiles": "C([O:3][C:4](=[O:33])[C:5]([NH:29]C(=O)C)([CH2:11][C:12]1[CH:21]=[C:20]([N+:22]([O-:24])=[O:23])[CH:19]=[C:18]2[C:13]=1[N:14]=[C:15]([O:27]C)[C:16]([O:25]C)=[N:17]2)C(OCC)=O)C\u003eCl\u003e[NH2:29][CH:5]([CH2:11][C:12]1[CH:21]=[C:20]([N+:22]([O-:24])=[O:23])[CH:19]=[C:18]2[C:13]=1[NH:14][C:15](=[O:27])[C:16](=[O:25])[NH:17]2)[C…",
          "reaction_smiles": "CCOC(=O)C(Cc1cc([N+](=O)[O-])cc2nc(OC)c(OC)nc12)(NC(C)=O)C(=O)OCC\u003eCl\u003eNC(Cc1cc([N+](=O)[O-])cc2[nH]c(=O)c(=O)[nH]c12)C(=O)O",
          "canonical_reaction_smiles": "CCOC(=O)C(Cc1cc([N+](=O)[O-])cc2nc(OC)c(OC)nc12)(NC(C)=O)C(=O)OCC\u003e\u003eNC(Cc1cc([N+](=O)[O-])cc2[nH]c(=O)c(=O)[nH]c12)C(=O)O",
          "reactants": "CCOC(=O)C(Cc1cc([N+](=O)[O-])cc2nc(OC)c(OC)nc12)(NC(C)=O)C(=O)OCC",
          "products": "NC(Cc1cc([N+](=O)[O-])cc2[nH]c(=O)c(=O)[nH]c12)C(=O)O",
          "agents": "Cl",
          "reagents": "",
          "catalysts": "",
          "ligands": "",
          "bases": "",
          "additives": "",
          "agent_1": "Cl",
          "agent_2": "",
          "agent_3": "",
          "solvents": "",
          "solvent_1": "",
          "solvent_2": "",
          "temperature_c": "",
          "temperature_plausible": "",
          "time_hours": "",
          "pressure_bar": "",
          "atmosphere": "",
          "stirring": "",
          "flow": "",
          "photochemistry": "",
          "electrochemistry": "",
          "reported_yield": "",
          "yield_valid_0_100": "",
          "condition_completeness": "0.142857",
          "condition_mask_json": "{\"agent_1\":true,\"agent_2\":false,\"agent_3\":false,\"solvent_1\":false,\"solvent_2\":false,\"temperature_c\":false,\"time_hours\":false}",
          "conditions_json": "",
          "action_sequence": "",
          "action_score": "",
          "procedure_details": "A suspension of 0.29 g (0.62 mmol) of 2-acetylamino-2-(2,3-dimethoxy-7-nitro-quinoxalin-5-ylmethyl)-malonic acid diethyl ester in 6 ml of 6N hydrochloric acid is heated at reflux for 24 hours and then concentrated to dryness under reduced pressure. After boiling the residue up with water, centrifugation and drying, th…",
          "date_of_experiment": "",
          "grant_date": "2000-01-01",
          "source_dataset_id": "ord_dataset-8cd3720738054d76b936f66e14d8cba6",
          "upstream_split": "train",
          "synrxn_split": "",
          "source": "ORDerly-condition v4",
          "citation": "10.1021/acs.jcim.4c00292",
          "license_spdx": "CC-BY-4.0",
          "license_url": "https://creativecommons.org/licenses/by/4.0/",
          "provenance": "10.6084/m9.figshare.23298467.v4; orderly_condition_train.parquet",
          "duplicate_group": "experiment:89de37826bee82f7c4b6445f882510da0984dbd40a2095697b6d5ea3053d2ecc",
          "chemical_split_group": "reaction:596b9050a7667cd8b9895f8f88b142426595e633a59f906fc5a9dbf3c5e185b2",
          "condition_group": "condition:03fea1cbf8bc6ede9aaaf06ceb501eb7d6f70e0b1f4ba24b20691647cb9bb290",
          "source_metadata_json": "{\"extracted_from_file\":\"ord_dataset-8cd3720738054d76b936f66e14d8cba6\",\"is_mapped\":\"True\"}"
        },
        {
          "sample_id": "orderly_condition:1217213",
          "dataset": "orderly_condition",
          "source_record_id": "1217213",
          "source_index": "2",
          "raw_reaction_smiles": "[N:1]([C:4]1[CH:5]=[CH:6][C:7]([CH3:28])=[C:8]([C:10]([C:12]2[CH:17]=[CH:16][C:15]([NH:18][C:19]3[CH:24]=[CH:23][C:22]([F:25])=[CH:21][C:20]=3[F:26])=[CH:14][C:13]=2[Cl:27])=[O:11])[CH:9]=1)=[N+:2]=[N-:3].[CH2:29]([OH:34])[CH:30]=[CH:31][C:32]#[CH:33]\u003e\u003e[Cl:27][C:13]1[CH:14]=[C:15]([NH:18][C:19]2[CH:24]=[CH:23][C:22]([…",
          "reaction_smiles": "C#CC=CCO.Cc1ccc(N=[N+]=[N-])cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl\u003e\u003eCc1ccc(-n2cc(C=CCO)nn2)cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl",
          "canonical_reaction_smiles": "C#CC=CCO.Cc1ccc(N=[N+]=[N-])cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl\u003e\u003eCc1ccc(-n2cc(C=CCO)nn2)cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl",
          "reactants": "C#CC=CCO.Cc1ccc(N=[N+]=[N-])cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl",
          "products": "Cc1ccc(-n2cc(C=CCO)nn2)cc1C(=O)c1ccc(Nc2ccc(F)cc2F)cc1Cl",
          "agents": "",
          "reagents": "",
          "catalysts": "",
          "ligands": "",
          "bases": "",
          "additives": "",
          "agent_1": "",
          "agent_2": "",
          "agent_3": "",
          "solvents": "",
          "solvent_1": "",
          "solvent_2": "",
          "temperature_c": "",
          "temperature_plausible": "",
          "time_hours": "",
          "pressure_bar": "",
          "atmosphere": "",
          "stirring": "",
          "flow": "",
          "photochemistry": "",
          "electrochemistry": "",
          "reported_yield": "",
          "yield_valid_0_100": "",
          "condition_completeness": "0.000000",
          "condition_mask_json": "{\"agent_1\":false,\"agent_2\":false,\"agent_3\":false,\"solvent_1\":false,\"solvent_2\":false,\"temperature_c\":false,\"time_hours\":false}",
          "conditions_json": "",
          "action_sequence": "",
          "action_score": "",
          "procedure_details": "The reaction was carried out similarly as described in the preparation of compound 116, using compound 434 (0.15 mmol) and pent-2-en-4-yn-1-ol (0.30 mmol). The crude product was purified by continuous gradient flash chromatography using EtOAc/petroleum ether (40-60) 30:70 to 50:50 as the eluent to afford the title com…",
          "date_of_experiment": "",
          "grant_date": "2012-01-01",
          "source_dataset_id": "ord_dataset-dc3bb1b1ac4e4229a3fc28fb559a9777",
          "upstream_split": "train",
          "synrxn_split": "",
          "source": "ORDerly-condition v4",
          "citation": "10.1021/acs.jcim.4c00292",
          "license_spdx": "CC-BY-4.0",
          "license_url": "https://creativecommons.org/licenses/by/4.0/",
          "provenance": "10.6084/m9.figshare.23298467.v4; orderly_condition_train.parquet",
          "duplicate_group": "experiment:785dd10e0ec3f5d55bf3260f15944cc379316f42dd008c6a7b69637f89832364",
          "chemical_split_group": "reaction:877fca3ecf2b15c19e3af221aab6eec06b0f47d75b89fe8a5d85334ccc068ad6",
          "condition_group": "condition:d6f7cb643a5d5e4bea3c76aa27c4790c0ba1d89ec5ab4279855e8e8b9d2a81b7",
          "source_metadata_json": "{\"extracted_from_file\":\"ord_dataset-dc3bb1b1ac4e4229a3fc28fb559a9777\",\"is_mapped\":\"True\"}"
        },
        {
          "sample_id": "orderly_condition:699925",
          "dataset": "orderly_condition",
          "source_record_id": "699925",
          "source_index": "3",
          "raw_reaction_smiles": "C[O:2][C:3](=[O:23])[C@H:4]([CH2:13][S:14][C:15]1[CH:20]=[CH:19][C:18]([Br:21])=[CH:17][C:16]=1[NH2:22])[NH:5][C:6]([O:8][C:9]([CH3:12])([CH3:11])[CH3:10])=[O:7].[OH-].[Na+]\u003eCC(OC)(C)C\u003e[C:9]([O:8][C:6]([NH:5][C@H:4]([C:3]([OH:23])=[O:2])[CH2:13][S:14][C:15]1[CH:20]=[CH:19][C:18]([Br:21])=[CH:17][C:16]=1[NH2:22])=[O:7]…",
          "reaction_smiles": "COC(=O)[C@H](CSc1ccc(Br)cc1N)NC(=O)OC(C)(C)C\u003eCOC(C)(C)C.[Na+].[OH-]\u003eCC(C)(C)OC(=O)N[C@@H](CSc1ccc(Br)cc1N)C(=O)O",
          "canonical_reaction_smiles": "COC(=O)[C@H](CSc1ccc(Br)cc1N)NC(=O)OC(C)(C)C\u003e\u003eCC(C)(C)OC(=O)N[C@@H](CSc1ccc(Br)cc1N)C(=O)O",
          "reactants": "COC(=O)[C@H](CSc1ccc(Br)cc1N)NC(=O)OC(C)(C)C",
          "products": "CC(C)(C)OC(=O)N[C@@H](CSc1ccc(Br)cc1N)C(=O)O",
          "agents": "[Na+].[OH-]",
          "reagents": "",
          "catalysts": "",
          "ligands": "",
          "bases": "",
          "additives": "",
          "agent_1": "[Na+]",
          "agent_2": "[OH-]",
          "agent_3": "",
          "solvents": "COC(C)(C)C",
          "solvent_1": "COC(C)(C)C",
          "solvent_2": "",
          "temperature_c": "",
          "temperature_plausible": "",
          "time_hours": "33",
          "pressure_bar": "",
          "atmosphere": "",
          "stirring": "",
          "flow": "",
          "photochemistry": "",
          "electrochemistry": "",
          "reported_yield": "99.9",
          "yield_valid_0_100": "true",
          "condition_completeness": "0.571429",
          "condition_mask_json": "{\"agent_1\":true,\"agent_2\":true,\"agent_3\":false,\"solvent_1\":true,\"solvent_2\":false,\"temperature_c\":false,\"time_hours\":true}",
          "conditions_json": "",
          "action_sequence": "",
          "action_score": "",
          "procedure_details": "1.65 g (3.99 mmol) of N-tert-butoxycarbonyl-3-(2-amino-4-bromophenylthio)-L-alanine methyl ester (98%) was dissolved in 65 ml TBME and emulsified in 240 ml buffer solution (0.1M sodium chloride; 20 mM sodium phosphate pH 7.5) under vigorous stirring. 0.75 ml Alcalase 2.4 L [a subtilisin Carlsberg from Novo Nordisk] wa…",
          "date_of_experiment": "",
          "grant_date": "2006-01-01",
          "source_dataset_id": "ord_dataset-bbd7e53f000345838ad4920a07a169ff",
          "upstream_split": "train",
          "synrxn_split": "",
          "source": "ORDerly-condition v4",
          "citation": "10.1021/acs.jcim.4c00292",
          "license_spdx": "CC-BY-4.0",
          "license_url": "https://creativecommons.org/licenses/by/4.0/",
          "provenance": "10.6084/m9.figshare.23298467.v4; orderly_condition_train.parquet",
          "duplicate_group": "experiment:c93abdd1f5d2325720814ca4583b56d17b620dc2163ff254eeea7abd818a06fa",
          "chemical_split_group": "reaction:c9106fcbad6f8a9f155892e27c76786a03e3160e9d513904524cb9adddb10ace",
          "condition_group": "condition:15d609a98cd60b006fafa0eb8f33e0662fd453f89b8d9fcf4b95e35333f720e2",
          "source_metadata_json": "{\"extracted_from_file\":\"ord_dataset-bbd7e53f000345838ad4920a07a169ff\",\"is_mapped\":\"True\"}"
        },
        {
          "sample_id": "orderly_condition:682218",
          "dataset": "orderly_condition",
          "source_record_id": "682218",
          "source_index": "4",
          "raw_reaction_smiles": "[Br:1][C:2]1[CH:7]=[CH:6][C:5]([N:8]([CH:19]2[CH2:21][CH2:20]2)[CH2:9][CH2:10][CH2:11][C:12]([O:14]C(C)(C)C)=[O:13])=[C:4]([CH:22]=O)[CH:3]=1.CC(C)([O-])C.[K+]\u003eC1COCC1\u003e[Br:1][C:2]1[CH:7]=[CH:6][C:5]2[N:8]([CH:19]3[CH2:20][CH2:21]3)[CH2:9][CH2:10][C:11]([C:12]([OH:14])=[O:13])=[CH:22][C:4]=2[CH:3]=1",
          "reaction_smiles": "CC(C)(C)OC(=O)CCCN(c1ccc(Br)cc1C=O)C1CC1\u003eC1CCOC1.CC(C)(C)[O-].[K+]\u003eO=C(O)C1=Cc2cc(Br)ccc2N(C2CC2)CC1",
          "canonical_reaction_smiles": "CC(C)(C)OC(=O)CCCN(c1ccc(Br)cc1C=O)C1CC1\u003e\u003eO=C(O)C1=Cc2cc(Br)ccc2N(C2CC2)CC1",
          "reactants": "CC(C)(C)OC(=O)CCCN(c1ccc(Br)cc1C=O)C1CC1",
          "products": "O=C(O)C1=Cc2cc(Br)ccc2N(C2CC2)CC1",
          "agents": "CC(C)(C)[O-].[K+]",
          "reagents": "",
          "catalysts": "",
          "ligands": "",
          "bases": "",
          "additives": "",
          "agent_1": "CC(C)(C)[O-]",
          "agent_2": "[K+]",
          "agent_3": "",
          "solvents": "C1CCOC1",
          "solvent_1": "C1CCOC1",
          "solvent_2": "",
          "temperature_c": "55",
          "temperature_plausible": "true",
          "time_hours": "",
          "pressure_bar": "",
          "atmosphere": "",
          "stirring": "",
          "flow": "",
          "photochemistry": "",
          "electrochemistry": "",
          "reported_yield": "54.6",
          "yield_valid_0_100": "true",
          "condition_completeness": "0.571429",
          "condition_mask_json": "{\"agent_1\":true,\"agent_2\":true,\"agent_3\":false,\"solvent_1\":true,\"solvent_2\":false,\"temperature_c\":true,\"time_hours\":false}",
          "conditions_json": "",
          "action_sequence": "",
          "action_score": "",
          "procedure_details": "In THF (10 ml) was dissolved t-butyl N-(4-bromo-2-formylphenyl)-N-cyclopropyl-4-aminobutyrate (1 g). To the solution was added potassium t-butoxide (0.59 g), and the mixture was heated at 55° C. for 1.5 hours. The solvent was evaporated, which was extracted with water. The aqueous layer was washed with ethyl acetate, …",
          "date_of_experiment": "",
          "grant_date": "2005-01-01",
          "source_dataset_id": "ord_dataset-3947f3e1be17462c8f7c7e6ea6e57d0a",
          "upstream_split": "train",
          "synrxn_split": "",
          "source": "ORDerly-condition v4",
          "citation": "10.1021/acs.jcim.4c00292",
          "license_spdx": "CC-BY-4.0",
          "license_url": "https://creativecommons.org/licenses/by/4.0/",
          "provenance": "10.6084/m9.figshare.23298467.v4; orderly_condition_train.parquet",
          "duplicate_group": "experiment:fbd3a6a2d4d998c9f9218799a5320c31bbdb85f98126900fc632487aaaab6890",
          "chemical_split_group": "reaction:b6451688d2ea3d04b6c03f06f08953e61c371c7a8db8fe5de0a8bd90a793cd7c",
          "condition_group": "condition:3a9372eb83e1eb38d2ecec44672c25b085765d99bfadbdcbc09e5eb1444b572e",
          "source_metadata_json": "{\"extracted_from_file\":\"ord_dataset-3947f3e1be17462c8f7c7e6ea6e57d0a\",\"is_mapped\":\"True\"}"
        }
      ],
      "split_counts": {
        "test": 65441,
        "train": 625664
      },
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 0,
        "reaction_smiles": 0,
        "canonical_reaction_smiles": 0,
        "reactants": 0,
        "products": 0,
        "agents": 264395,
        "reagents": 691105,
        "catalysts": 691105,
        "ligands": 691105,
        "bases": 691105,
        "additives": 691105,
        "agent_1": 264395,
        "agent_2": 425318,
        "agent_3": 606245,
        "solvents": 162196,
        "solvent_1": 162196,
        "solvent_2": 454356,
        "temperature_c": 367629,
        "temperature_plausible": 367629,
        "time_hours": 370363,
        "pressure_bar": 691105,
        "atmosphere": 691105,
        "stirring": 691105,
        "flow": 691105,
        "photochemistry": 691105,
        "electrochemistry": 691105,
        "reported_yield": 326007,
        "yield_valid_0_100": 326007,
        "condition_completeness": 0,
        "condition_mask_json": 0,
        "conditions_json": 691105,
        "action_sequence": 691105,
        "action_score": 691105,
        "procedure_details": 0,
        "date_of_experiment": 691105,
        "grant_date": 0,
        "source_dataset_id": 0,
        "upstream_split": 0,
        "synrxn_split": 691105,
        "source": 0,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "condition_group": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "agents": {
          "kind": "categorical",
          "count": 426710,
          "unique": 7085,
          "top": [
            {
              "value": "Cl",
              "count": 48403
            },
            {
              "value": "O=C([O-])[O-].[K+]",
              "count": 24742
            },
            {
              "value": "[Pd]",
              "count": 22066
            },
            {
              "value": "[H-].[Na+]",
              "count": 20713
            },
            {
              "value": "[Na+].[OH-]",
              "count": 19918
            },
            {
              "value": "Cl.[Na+].[OH-]",
              "count": 9650
            },
            {
              "value": "O=C([O-])O.[Na+]",
              "count": 7686
            },
            {
              "value": "[Na+]",
              "count": 7662
            }
          ]
        },
        "solvents": {
          "kind": "categorical",
          "count": 528909,
          "unique": 1974,
          "top": [
            {
              "value": "C1CCOC1",
              "count": 41278
            },
            {
              "value": "CO",
              "count": 34578
            },
            {
              "value": "CCO",
              "count": 30227
            },
            {
              "value": "CN(C)C=O",
              "count": 29110
            },
            {
              "value": "ClCCl",
              "count": 27273
            },
            {
              "value": "O",
              "count": 15208
            },
            {
              "value": "CN(C)C=O.O",
              "count": 14938
            },
            {
              "value": "CCN(CC)CC.ClCCl",
              "count": 11732
            }
          ]
        },
        "temperature_c": {
          "kind": "numeric",
          "count": 323476,
          "min": -230.0,
          "max": 7580.0,
          "mean": 38.98761351692471
        },
        "time_hours": {
          "kind": "numeric",
          "count": 320742,
          "min": 0.0,
          "max": 2160.0,
          "mean": 8.615734858546745
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "CC(C)n1cc(C(=O)O)c2ccc(Cl)cc21.Nc1nccs1\u003eClCCl.O=C1CCC(=O)N1Br.c1ccc(P(c2ccccc2)c2ccccc2)cc1\u003eCC(C)n1cc(C(=O)Nc2nccs2)c2ccc(Cl)cc21",
      "depiction": "_static/catalog-reactions/condition-orderly_condition.svg"
    },
    {
      "id": "feasibility/frea_corpus",
      "task": "feasibility",
      "name": "frea_corpus",
      "title": "FREA generated-label supervision",
      "description": "Complete upstream corpus with recorded-positive and generated-negative labels in separate evidence tiers.",
      "benchmark_role": "Complete upstream corpus with recorded-positive and generated-negative labels in separate evidence tiers.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "frea2026"
      ],
      "targets": [
        "feasible"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "split_column": "upstream_split",
      "split_values": [
        "train",
        "test"
      ],
      "split_status": "published",
      "evidence_tiers": [
        "upstream_positive",
        "generated_negative"
      ],
      "chemical_grouping": "Exact reaction-text hash; canonical chemical/source independence is unclaimed.",
      "rows": 14115057,
      "size": 1294268197,
      "sha256": "b7128dd8911c51f55b6740504710e621f736997a1b9c8a42594d7540ca25d8d3",
      "columns": [
        "sample_id",
        "dataset",
        "reaction_smiles",
        "reactants",
        "products",
        "feasible",
        "evidence_tier",
        "label_method",
        "negative_method",
        "upstream_split",
        "source_record_id",
        "source_index",
        "exact_reaction_group",
        "additional_note",
        "failure_reasons",
        "difficulty"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "feasible": {
          "role": "target",
          "description": "Binary source feasibility label; consult evidence_tier for its meaning.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "evidence_tier": {
          "role": "provenance",
          "description": "Expert judgment, upstream-positive record, or generated-negative supervision.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label_method": {
          "role": "provenance",
          "description": "Upstream expert judgment, positive-record labeling or generated negative method; withheld from predictive input.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "negative_method": {
          "role": "provenance",
          "description": "Upstream generation method; withheld from feasibility model inputs.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "exact_reaction_group": {
          "role": "group",
          "description": "SHA-256 group of exact recorded reaction text, without a chemical-independence claim.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "additional_note": {
          "role": "provenance",
          "description": "Source expert note or rationale; retained verbatim and withheld from predictive input.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "failure_reasons": {
          "role": "provenance",
          "description": "Source failure-reason annotation; not a measured experimental outcome.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "difficulty": {
          "role": "provenance",
          "description": "Source annotated difficulty; withheld from predictive input.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "frea_corpus:dfec130795f4:train:0",
          "dataset": "frea_corpus",
          "reaction_smiles": "CCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)OC)cc1.[Na+].[OH-]\u003e\u003eCCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)O)cc1",
          "reactants": "CCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)OC)cc1.[Na+].[OH-]",
          "products": "CCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)O)cc1",
          "feasible": "1",
          "evidence_tier": "upstream_positive",
          "label_method": "upstream_label",
          "negative_method": "",
          "upstream_split": "train",
          "source_record_id": "train.csv:0",
          "source_index": "0",
          "exact_reaction_group": "raw-3e03c4aa53a6c204f6f7e2144a8c7d449841f117c0a89a2ad4cd96d9873a5b7a",
          "additional_note": "",
          "failure_reasons": "",
          "difficulty": ""
        },
        {
          "sample_id": "frea_corpus:dfec130795f4:train:1",
          "dataset": "frea_corpus",
          "reaction_smiles": "CCO.CCOC(=O)CCc1cn(Cc2ccc(OCc3ccccc3)c(OC)c2)nc1OCC\u003e\u003eCCOC(=O)CCc1cn(Cc2ccc(O)c(OC)c2)nc1OCC",
          "reactants": "CCO.CCOC(=O)CCc1cn(Cc2ccc(OCc3ccccc3)c(OC)c2)nc1OCC",
          "products": "CCOC(=O)CCc1cn(Cc2ccc(O)c(OC)c2)nc1OCC",
          "feasible": "1",
          "evidence_tier": "upstream_positive",
          "label_method": "upstream_label",
          "negative_method": "",
          "upstream_split": "train",
          "source_record_id": "train.csv:1",
          "source_index": "1",
          "exact_reaction_group": "raw-e33852516a24b411f6f934cdfbcef108fdd78d3c83219d4193cecdae35efd110",
          "additional_note": "",
          "failure_reasons": "",
          "difficulty": ""
        },
        {
          "sample_id": "frea_corpus:dfec130795f4:train:2",
          "dataset": "frea_corpus",
          "reaction_smiles": "Br.CC(=O)N(c1ccccc1[N+](=O)[O-])C1CCN(Cc2ccccc2)CC1.[H][H]\u003e\u003eCc1nc2ccccc2n1C1CCNCC1",
          "reactants": "Br.CC(=O)N(c1ccccc1[N+](=O)[O-])C1CCN(Cc2ccccc2)CC1.[H][H]",
          "products": "Cc1nc2ccccc2n1C1CCNCC1",
          "feasible": "1",
          "evidence_tier": "upstream_positive",
          "label_method": "upstream_label",
          "negative_method": "",
          "upstream_split": "train",
          "source_record_id": "train.csv:2",
          "source_index": "2",
          "exact_reaction_group": "raw-f03453acee928951c205af381c6b58622779529c1332e5a150ec39b27f15f73e",
          "additional_note": "",
          "failure_reasons": "",
          "difficulty": ""
        },
        {
          "sample_id": "frea_corpus:dfec130795f4:train:3",
          "dataset": "frea_corpus",
          "reaction_smiles": "CCCC(Br)c1cnc(-c2c(C)ccc(O)c2C)c2ccccc12.CCO\u003e\u003eCCCC(OCC)c1cnc(-c2c(C)ccc(O)c2C)c2ccccc12",
          "reactants": "CCCC(Br)c1cnc(-c2c(C)ccc(O)c2C)c2ccccc12.CCO",
          "products": "CCCC(OCC)c1cnc(-c2c(C)ccc(O)c2C)c2ccccc12",
          "feasible": "1",
          "evidence_tier": "upstream_positive",
          "label_method": "upstream_label",
          "negative_method": "",
          "upstream_split": "train",
          "source_record_id": "train.csv:3",
          "source_index": "3",
          "exact_reaction_group": "raw-1de2d2757eee998cb3324130a4b65508203386d8cd4ad1722c653c4390ad9de6",
          "additional_note": "",
          "failure_reasons": "",
          "difficulty": ""
        },
        {
          "sample_id": "frea_corpus:dfec130795f4:train:4",
          "dataset": "frea_corpus",
          "reaction_smiles": "CC(C)(C)[C@@H]1COC(=O)N1.Cc1ccc(N2CCN(C(=O)c3ccc(Br)cc3S(C)(=O)=O)CC2)c(C)c1\u003e\u003eCc1ccc(N2CCN(C(=O)c3ccc(N4C(=O)OCC4C(C)(C)C)cc3S(C)(=O)=O)CC2)c(C)c1",
          "reactants": "CC(C)(C)[C@@H]1COC(=O)N1.Cc1ccc(N2CCN(C(=O)c3ccc(Br)cc3S(C)(=O)=O)CC2)c(C)c1",
          "products": "Cc1ccc(N2CCN(C(=O)c3ccc(N4C(=O)OCC4C(C)(C)C)cc3S(C)(=O)=O)CC2)c(C)c1",
          "feasible": "1",
          "evidence_tier": "upstream_positive",
          "label_method": "upstream_label",
          "negative_method": "",
          "upstream_split": "train",
          "source_record_id": "train.csv:4",
          "source_index": "4",
          "exact_reaction_group": "raw-21a45252f30465dc421496633a5b0c858b4cba55798103921ce0035c1acb82a5",
          "additional_note": "",
          "failure_reasons": "",
          "difficulty": ""
        }
      ],
      "split_counts": {
        "test": 1266624,
        "train": 12848433
      },
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "reaction_smiles": 0,
        "reactants": 0,
        "products": 0,
        "feasible": 0,
        "evidence_tier": 0,
        "label_method": 0,
        "negative_method": 877906,
        "upstream_split": 0,
        "source_record_id": 0,
        "source_index": 0,
        "exact_reaction_group": 0,
        "additional_note": 14115057,
        "failure_reasons": 14115057,
        "difficulty": 14115057
      },
      "target_summaries": {
        "feasible": {
          "kind": "numeric",
          "count": 14115057,
          "min": 0.0,
          "max": 1.0,
          "mean": 0.06219641904386217
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "CCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)OC)cc1.[Na+].[OH-]\u003e\u003eCCCCCc1ccc(/C=C/C(=O)Nc2ccccc2C(=O)O)cc1",
      "depiction": "_static/catalog-reactions/feasibility-frea_corpus.svg"
    },
    {
      "id": "feasibility/frea_expert",
      "task": "feasibility",
      "name": "frea_expert",
      "title": "FREA expert feasibility judgments",
      "description": "751 expert-labeled reaction proposals; feasibility is distinct from experimental success or yield.",
      "benchmark_role": "751 expert-labeled reaction proposals; feasibility is distinct from experimental success or yield.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "frea2026"
      ],
      "targets": [
        "feasible"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "split_column": "upstream_split",
      "split_values": [
        "test"
      ],
      "split_status": "published",
      "evidence_tiers": [
        "expert_judgment"
      ],
      "chemical_grouping": "Exact reaction-text hash; canonical chemical/source independence is unclaimed.",
      "rows": 751,
      "size": 83907,
      "sha256": "e9495a288e404d1ef6ff188f28809e9946e153d1ba6d67175ca13763d107507f",
      "columns": [
        "sample_id",
        "dataset",
        "reaction_smiles",
        "reactants",
        "products",
        "feasible",
        "evidence_tier",
        "label_method",
        "negative_method",
        "upstream_split",
        "source_record_id",
        "source_index",
        "exact_reaction_group",
        "additional_note",
        "failure_reasons",
        "difficulty"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "feasible": {
          "role": "target",
          "description": "Binary source feasibility label; consult evidence_tier for its meaning.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "evidence_tier": {
          "role": "provenance",
          "description": "Expert judgment, upstream-positive record, or generated-negative supervision.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "label_method": {
          "role": "provenance",
          "description": "Upstream expert judgment, positive-record labeling or generated negative method; withheld from predictive input.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "negative_method": {
          "role": "provenance",
          "description": "Upstream generation method; withheld from feasibility model inputs.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "exact_reaction_group": {
          "role": "group",
          "description": "SHA-256 group of exact recorded reaction text, without a chemical-independence claim.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "additional_note": {
          "role": "provenance",
          "description": "Source expert note or rationale; retained verbatim and withheld from predictive input.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "failure_reasons": {
          "role": "provenance",
          "description": "Source failure-reason annotation; not a measured experimental outcome.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "difficulty": {
          "role": "provenance",
          "description": "Source annotated difficulty; withheld from predictive input.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "frea_expert:8a8dc6448e59:test:0",
          "dataset": "frea_expert",
          "reaction_smiles": "N#C[S-].Nc1cc(I)cc(I)c1\u003e\u003eNC(=S)Nc1cc(I)cc(I)c1",
          "reactants": "N#C[S-].Nc1cc(I)cc(I)c1",
          "products": "NC(=S)Nc1cc(I)cc(I)c1",
          "feasible": "1",
          "evidence_tier": "expert_judgment",
          "label_method": "expert_judgment",
          "negative_method": "",
          "upstream_split": "test",
          "source_record_id": "test.csv:0",
          "source_index": "0",
          "exact_reaction_group": "raw-6c5eb81124f9abc225b48fe694ff73a5b3ef6f4c0fc988a46e09dcbb30f3642e",
          "additional_note": "no_identified_caveat",
          "failure_reasons": "",
          "difficulty": "Easy"
        },
        {
          "sample_id": "frea_expert:8a8dc6448e59:test:1",
          "dataset": "frea_expert",
          "reaction_smiles": "Nc1cc(I)cc(I)c1.S=C(n1ccnc1)n1ccnc1\u003e\u003eNC(=S)Nc1cc(I)cc(I)c1",
          "reactants": "Nc1cc(I)cc(I)c1.S=C(n1ccnc1)n1ccnc1",
          "products": "NC(=S)Nc1cc(I)cc(I)c1",
          "feasible": "0",
          "evidence_tier": "expert_judgment",
          "label_method": "expert_judgment",
          "negative_method": "",
          "upstream_split": "test",
          "source_record_id": "test.csv:1",
          "source_index": "1",
          "exact_reaction_group": "raw-f9f3036eee88c8f2a5f6953c018794aea9756ed625211335108583ffc4a21a5a",
          "additional_note": "",
          "failure_reasons": "requires_isolated_steps",
          "difficulty": "Easy"
        },
        {
          "sample_id": "frea_expert:8a8dc6448e59:test:2",
          "dataset": "frea_expert",
          "reaction_smiles": "CC(C)(C)OC(=O)NC(=S)Nc1cc(I)cc(I)c1\u003e\u003eNC(=S)Nc1cc(I)cc(I)c1",
          "reactants": "CC(C)(C)OC(=O)NC(=S)Nc1cc(I)cc(I)c1",
          "products": "NC(=S)Nc1cc(I)cc(I)c1",
          "feasible": "1",
          "evidence_tier": "expert_judgment",
          "label_method": "expert_judgment",
          "negative_method": "",
          "upstream_split": "test",
          "source_record_id": "test.csv:2",
          "source_index": "2",
          "exact_reaction_group": "raw-10922839755637d785b2f967f4e63591c026f90489c2423fe07b31e15ad89e70",
          "additional_note": "no_identified_caveat",
          "failure_reasons": "",
          "difficulty": "Easy"
        },
        {
          "sample_id": "frea_expert:8a8dc6448e59:test:3",
          "dataset": "frea_expert",
          "reaction_smiles": "CCN(CC)CC.S=C=Nc1cc(I)cc(I)c1\u003e\u003eNC(=S)Nc1cc(I)cc(I)c1",
          "reactants": "CCN(CC)CC.S=C=Nc1cc(I)cc(I)c1",
          "products": "NC(=S)Nc1cc(I)cc(I)c1",
          "feasible": "1",
          "evidence_tier": "expert_judgment",
          "label_method": "expert_judgment",
          "negative_method": "",
          "upstream_split": "test",
          "source_record_id": "test.csv:3",
          "source_index": "3",
          "exact_reaction_group": "raw-f94d3b78c0b53e41c2b4ecc53b3ec9ecec2620177935f6687f5542684fc6544d",
          "additional_note": "missing_auxiliary_reagent",
          "failure_reasons": "",
          "difficulty": "Easy"
        },
        {
          "sample_id": "frea_expert:8a8dc6448e59:test:4",
          "dataset": "frea_expert",
          "reaction_smiles": "CC(=O)NCCS(=O)(=O)N1CCN(S(=O)(=O)c2ccc(-c3ccc(F)cc3)s2)[C@@H](C(=O)O)C1.C[Si](C)(C)ON\u003e\u003eCC(=O)NCCS(=O)(=O)N1CCN(S(=O)(=O)c2ccc(-c3ccc(F)cc3)s2)[C@@H](C(=O)NO)C1",
          "reactants": "CC(=O)NCCS(=O)(=O)N1CCN(S(=O)(=O)c2ccc(-c3ccc(F)cc3)s2)[C@@H](C(=O)O)C1.C[Si](C)(C)ON",
          "products": "CC(=O)NCCS(=O)(=O)N1CCN(S(=O)(=O)c2ccc(-c3ccc(F)cc3)s2)[C@@H](C(=O)NO)C1",
          "feasible": "1",
          "evidence_tier": "expert_judgment",
          "label_method": "expert_judgment",
          "negative_method": "",
          "upstream_split": "test",
          "source_record_id": "test.csv:4",
          "source_index": "4",
          "exact_reaction_group": "raw-03202f28db445a407ff4e0f85f4df8b1f1314e63ec6f2b37fa750875a6ca08c3",
          "additional_note": "no_identified_caveat",
          "failure_reasons": "",
          "difficulty": "Medium"
        }
      ],
      "split_counts": {
        "test": 751
      },
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "reaction_smiles": 0,
        "reactants": 0,
        "products": 0,
        "feasible": 0,
        "evidence_tier": 0,
        "label_method": 0,
        "negative_method": 751,
        "upstream_split": 0,
        "source_record_id": 0,
        "source_index": 0,
        "exact_reaction_group": 0,
        "additional_note": 410,
        "failure_reasons": 341,
        "difficulty": 0
      },
      "target_summaries": {
        "feasible": {
          "kind": "numeric",
          "count": 751,
          "min": 0.0,
          "max": 1.0,
          "mean": 0.4540612516644474
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "N#C[S-].Nc1cc(I)cc(I)c1\u003e\u003eNC(=S)Nc1cc(I)cc(I)c1",
      "depiction": "_static/catalog-reactions/feasibility-frea_expert.svg"
    },
    {
      "id": "mechanism/synepd_polar",
      "task": "mechanism",
      "name": "synepd_polar",
      "title": "SynEPD polar mechanism annotations",
      "description": "Curated electron-pushing annotations preserving source order, exact and normalized representations, and diagnostic-only delta-consistent cases.",
      "benchmark_role": "Curated electron-pushing annotations preserving source order, exact and normalized representations, and diagnostic-only delta-consistent cases.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "synepd2026"
      ],
      "targets": [
        "electron_path_json",
        "mechanism_record_json"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "split_column": "split",
      "split_values": [],
      "split_status": "none",
      "evidence_tiers": [
        "curated_reference_annotation"
      ],
      "chemical_grouping": "Source canonical overall reaction and stored RC/MC hashes; candidate holdouts require task-view qualification.",
      "rows": 1926,
      "size": 530952,
      "sha256": "bc31c8764b13cde89540c763d94691f64c1b460458a759ea6a757a9d0967a7ba",
      "columns": [
        "sample_id",
        "source_record_id",
        "source_case_id",
        "source_sqlite_id",
        "reaction_smiles",
        "electron_path_json",
        "mechanism_record_json",
        "representation_json",
        "taxonomy_json",
        "reaction_name",
        "overall_reaction_group",
        "rc_group",
        "mc_group",
        "reference_replay_status",
        "verification_level",
        "source_version",
        "license_spdx"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_case_id": {
          "role": "identifier",
          "description": "Published SynEPD case identifier, joined by case ID and checked against endpoints and arrows.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_sqlite_id": {
          "role": "identifier",
          "description": "SynEPD SQLite primary key; distinct from the JSON source ID.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "electron_path_json": {
          "role": "target",
          "description": "Original ordered paired-electron arrows serialized as JSON.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "mechanism_record_json": {
          "role": "target",
          "description": "Typed supplied mechanism; ordering preserves the source convention.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "representation_json": {
          "role": "provenance",
          "description": "Source representation and verification policy serialized as JSON.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "taxonomy_json": {
          "role": "provenance",
          "description": "Source reaction taxonomy serialized as JSON; withheld from mechanism inputs.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_name": {
          "role": "provenance",
          "description": "Source reaction name; withheld from mechanism inputs.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "overall_reaction_group": {
          "role": "group",
          "description": "Source canonical endpoint reaction hash; a grouping key rather than a physical-mechanism identity.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rc_group": {
          "role": "group",
          "description": "Source reaction-center hash; retained outside model input.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "mc_group": {
          "role": "group",
          "description": "Source mechanistic-center hash; retained outside model input.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reference_replay_status": {
          "role": "quality",
          "description": "Strict source-arrow replay status under the recorded representation policy; not physical mechanism verification.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "verification_level": {
          "role": "quality",
          "description": "EXACT, NORMALIZED or diagnostic DELTA_CONSISTENT source replay tier.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_version": {
          "role": "provenance",
          "description": "Pinned upstream release version.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "synepd-5f98aeceb2607d60cf5a",
          "source_record_id": "1",
          "source_case_id": "polar_000001",
          "source_sqlite_id": "1",
          "reaction_smiles": "[NH3+:2][H:4].[O-:1][CH3:3]\u003e\u003e[NH3:2].[O:1]([CH3:3])[H:4]",
          "electron_path_json": "[[\"LP-/Sigma+\",[1],[1,4]],[\"Sigma-/LP+\",[2,4],[2]]]",
          "mechanism_record_json": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3+:2][H:4].[O-:1][CH3:3]\u003e\u003e[NH3:2].[O:1]([CH3:3])[H:4]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":1,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\"…",
          "representation_json": "{\"mode\":\"exact\"}",
          "taxonomy_json": "[\"POLAR.01.01.001\"]",
          "reaction_name": "Alcohol protonation / deprotonation",
          "overall_reaction_group": "rxn-69c340870d29676acc6853a1746bde610cb2b138e63f43de786a7e9a510a2480",
          "rc_group": "f67cb7d83c586e5e6e2ee096b74dcd8b",
          "mc_group": "c50919932a4a2f4714c0275cdeac73dd",
          "reference_replay_status": "VALID",
          "verification_level": "EXACT",
          "source_version": "v0.4.1",
          "license_spdx": "CC-BY-4.0"
        },
        {
          "sample_id": "synepd-4c572d643a7a32badf93",
          "source_record_id": "2",
          "source_case_id": "polar_000002",
          "source_sqlite_id": "2",
          "reaction_smiles": "[NH3+:5][H:9].[c:1]1([O-:4])[cH:6][cH:2][cH:8][cH:3][cH:7]1\u003e\u003e[NH3:5].[c:1]1([O:4][H:9])[cH:6][cH:2][cH:8][cH:3][cH:7]1",
          "electron_path_json": "[[\"LP-/Sigma+\",[4],[4,9]],[\"Sigma-/LP+\",[5,9],[5]]]",
          "mechanism_record_json": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3+:5][H:9].[c:1]1([O-:4])[cH:6][cH:2][cH:8][cH:3][cH:7]1\u003e\u003e[NH3:5].[c:1]1([O:4][H:9])[cH:6][cH:2][cH:8][cH:3][cH:7]1\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":2,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[…",
          "representation_json": "{\"mode\":\"exact\"}",
          "taxonomy_json": "[\"POLAR.01.01.002\"]",
          "reaction_name": "Phenol protonation / deprotonation",
          "overall_reaction_group": "rxn-9ca3b3eca332b87d40ae8bc4df824e18f3f9ef1d148df365d2ab0536ebafc871",
          "rc_group": "f67cb7d83c586e5e6e2ee096b74dcd8b",
          "mc_group": "c50919932a4a2f4714c0275cdeac73dd",
          "reference_replay_status": "VALID",
          "verification_level": "EXACT",
          "source_version": "v0.4.1",
          "license_spdx": "CC-BY-4.0"
        },
        {
          "sample_id": "synepd-93c5304738d95f1d717c",
          "source_record_id": "3",
          "source_case_id": "polar_000003",
          "source_sqlite_id": "3",
          "reaction_smiles": "[NH3:4].[O:1]=[C:2]([CH3:3])[O:5][H:6]\u003e\u003e[NH3+:4][H:6].[O:1]=[C:2]([CH3:3])[O-:5]",
          "electron_path_json": "[[\"LP-/Sigma+\",[4],[4,6]],[\"Sigma-/LP+\",[5,6],[5]]]",
          "mechanism_record_json": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3:4].[O:1]=[C:2]([CH3:3])[O:5][H:6]\u003e\u003e[NH3+:4][H:6].[O:1]=[C:2]([CH3:3])[O-:5]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":3,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":nu…",
          "representation_json": "{\"mode\":\"exact\"}",
          "taxonomy_json": "[\"POLAR.01.01.003\"]",
          "reaction_name": "Carboxylic acid deprotonation",
          "overall_reaction_group": "rxn-4eae6f7d5614c300f28b85a245b338328bc59710192cc812a62793e380018c4a",
          "rc_group": "8e21df9e1db186f323015d2ed500cc99",
          "mc_group": "259cd2fd5b021ba60f721f2822d80f6e",
          "reference_replay_status": "VALID",
          "verification_level": "EXACT",
          "source_version": "v0.4.1",
          "license_spdx": "CC-BY-4.0"
        },
        {
          "sample_id": "synepd-d068884bbfec7cb96786",
          "source_record_id": "4",
          "source_case_id": "polar_000004",
          "source_sqlite_id": "4",
          "reaction_smiles": "[O-:1][C:3]([CH3:2])=[O:5].[OH2+:4][H:6]\u003e\u003e[O:1]([C:3]([CH3:2])=[O:5])[H:6].[OH2:4]",
          "electron_path_json": "[[\"LP-/Sigma+\",[1],[1,6]],[\"Sigma-/LP+\",[4,6],[4]]]",
          "mechanism_record_json": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[O-:1][C:3]([CH3:2])=[O:5].[OH2+:4][H:6]\u003e\u003e[O:1]([C:3]([CH3:2])=[O:5])[H:6].[OH2:4]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":4,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":…",
          "representation_json": "{\"mode\":\"exact\"}",
          "taxonomy_json": "[\"POLAR.01.01.004\"]",
          "reaction_name": "Carboxylate protonation",
          "overall_reaction_group": "rxn-3098621a98f05c40c03d136313c8a395bce7b547894fffa6c9035041096ca650",
          "rc_group": "e0c5da342c247be7444605c3f28da50f",
          "mc_group": "19d01aa6e995ae7a4cc7bdaaa3f4002e",
          "reference_replay_status": "VALID",
          "verification_level": "EXACT",
          "source_version": "v0.4.1",
          "license_spdx": "CC-BY-4.0"
        },
        {
          "sample_id": "synepd-4f602d645ee3163d68a0",
          "source_record_id": "5",
          "source_case_id": "polar_000005",
          "source_sqlite_id": "5",
          "reaction_smiles": "[NH2:1][CH3:2].[OH2+:3][H:4]\u003e\u003e[NH2+:1]([CH3:2])[H:4].[OH2:3]",
          "electron_path_json": "[[\"LP-/Sigma+\",[1],[1,4]],[\"Sigma-/LP+\",[3,4],[3]]]",
          "mechanism_record_json": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH2:1][CH3:2].[OH2+:3][H:4]\u003e\u003e[NH2+:1]([CH3:2])[H:4].[OH2:3]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":5,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"mo…",
          "representation_json": "{\"mode\":\"exact\"}",
          "taxonomy_json": "[\"POLAR.01.01.005\"]",
          "reaction_name": "Amine protonation",
          "overall_reaction_group": "rxn-146484a7e59c637ae34c56a53995afef262f9bc0c7506fb61d667182198ba348",
          "rc_group": "d637adc30bab7016abdd05e8a74abfd0",
          "mc_group": "0a54d40e35f5252c86142866b0779856",
          "reference_replay_status": "VALID",
          "verification_level": "EXACT",
          "source_version": "v0.4.1",
          "license_spdx": "CC-BY-4.0"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "source_record_id": 0,
        "source_case_id": 0,
        "source_sqlite_id": 0,
        "reaction_smiles": 0,
        "electron_path_json": 0,
        "mechanism_record_json": 0,
        "representation_json": 0,
        "taxonomy_json": 0,
        "reaction_name": 0,
        "overall_reaction_group": 0,
        "rc_group": 0,
        "mc_group": 0,
        "reference_replay_status": 0,
        "verification_level": 0,
        "source_version": 0,
        "license_spdx": 0
      },
      "target_summaries": {
        "electron_path_json": {
          "kind": "categorical",
          "count": 1926,
          "unique": 1879,
          "top": [
            {
              "value": "[[\"LP-/Sigma+\",[3],[2,3]],[\"Sigma-/LP+\",[1,2],[1]]]",
              "count": 5
            },
            {
              "value": "[[\"LP-/Sigma+\",[1],[1,4]],[\"Sigma-/LP+\",[2,4],[2]]]",
              "count": 3
            },
            {
              "value": "[[\"LP-/Sigma+\",[1],[1,4]],[\"Sigma-/LP+\",[3,4],[3]]]",
              "count": 3
            },
            {
              "value": "[[\"LP-/Sigma+\",[1],[1,3]],[\"Sigma-/LP+\",[3,4],[4]]]",
              "count": 3
            },
            {
              "value": "[[\"LP-/Sigma+\",[9],[3,9]],[\"Pi-/LP+\",[3,4],[4]],[\"Sigma-/LP+\",[9,21],[9]],[\"LP-/Sigma+\",[4],[4,21]],[\"LP-/Sigma+\",[9],[6,9]],[\"Pi-/LP+\",[6,7],[7]],[\"Sigma-/LP+\",[9,22],[9]],[\"LP-/Sigma+\",[7],[7,22]],[\"Sigma-/Pi+\",[5,24],[3,5]],[\"Sigma-/LP+\",[3,4],[4]],[\"LP-/Sigma+\",[4],[4,24]],[\"Sigma-/Pi+\",[20,25],[6,20]],[\"Sigma-/LP+\",[6,7],[7]],[\"LP-/Sigma+\",[7],[7,25]]]",
              "count": 3
            },
            {
              "value": "[[\"LP-/Sigma+\",[4],[4,6]],[\"Sigma-/LP+\",[5,6],[5]]]",
              "count": 2
            },
            {
              "value": "[[\"LP-/Sigma+\",[3],[3,4]],[\"Sigma-/LP+\",[2,4],[2]]]",
              "count": 2
            },
            {
              "value": "[[\"LP-/Sigma+\",[3],[3,5]],[\"Sigma-/LP+\",[4,5],[4]]]",
              "count": 2
            }
          ]
        },
        "mechanism_record_json": {
          "kind": "categorical",
          "count": 1926,
          "unique": 1926,
          "top": [
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3+:2][H:4].[O-:1][CH3:3]\u003e\u003e[NH3:2].[O:1]([CH3:3])[H:4]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":1,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[1],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[1,4],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[2,4],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[2],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3+:5][H:9].[c:1]1([O-:4])[cH:6][cH:2][cH:8][cH:3][cH:7]1\u003e\u003e[NH3:5].[c:1]1([O:4][H:9])[cH:6][cH:2][cH:8][cH:3][cH:7]1\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":2,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[4],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[4,9],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[5,9],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[5],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3:4].[O:1]=[C:2]([CH3:3])[O:5][H:6]\u003e\u003e[NH3+:4][H:6].[O:1]=[C:2]([CH3:3])[O-:5]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":3,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[4],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[4,6],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[5,6],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[5],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[O-:1][C:3]([CH3:2])=[O:5].[OH2+:4][H:6]\u003e\u003e[O:1]([C:3]([CH3:2])=[O:5])[H:6].[OH2:4]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":4,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[1],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[1,6],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[4,6],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[4],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH2:1][CH3:2].[OH2+:3][H:4]\u003e\u003e[NH2+:1]([CH3:2])[H:4].[OH2:3]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":5,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[1],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[1,4],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[3,4],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[3],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[CH:1](=[N:2][CH3:4])[CH3:3].[OH2+:5][H:6]\u003e\u003e[CH:1](=[N+:2]([CH3:4])[H:6])[CH3:3].[OH2:5]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":6,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[2],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[2,6],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[5,6],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[5],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[CH3:1][S-:3].[NH3+:2][H:4]\u003e\u003e[CH3:1][S:3][H:4].[NH3:2]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":7,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[3],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[3,4],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[2,4],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[2],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            },
            {
              "value": "{\"endpoint_stereo\":{},\"mapped_reaction\":\"[NH3:3].[OH+:1]([CH3:2])[H:4]\u003e\u003e[NH3+:3][H:4].[OH:1][CH3:2]\",\"metadata\":{},\"provenance\":{\"dataset\":\"SynEPD\",\"format\":\"legacy_epd\",\"source_record_id\":8,\"source_version\":\"v0.4.1\"},\"schema_version\":\"2.0.0-draft1\",\"steps\":[{\"groups\":[{\"group_id\":\"g1\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e1\",\"group_id\":\"g1\",\"metadata\":{\"legacy_action\":\"LP-/Sigma+\"},\"source\":{\"atom_maps\":[3],\"locus\":\"lp\"},\"target\":{\"atom_maps\":[3,4],\"locus\":\"\\u03c3\"}}]}],\"metadata\":{},\"step_id\":\"s1\",\"stereo_effects\":[],\"stereo_motions\":[]},{\"groups\":[{\"group_id\":\"g2\",\"macro\":null,\"metadata\":{},\"moves\":[{\"arrow_type\":\"curved\",\"coupling_id\":null,\"electron_count\":2,\"event_id\":\"e2\",\"group_id\":\"g2\",\"metadata\":{\"legacy_action\":\"Sigma-/LP+\"},\"source\":{\"atom_maps\":[1,4],\"locus\":\"\\u03c3\"},\"target\":{\"atom_maps\":[1],\"locus\":\"lp\"}}]}],\"metadata\":{},\"step_id\":\"s2\",\"stereo_effects\":[],\"stereo_motions\":[]}]}",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "[NH3+:2][H:4].[O-:1][CH3:3]\u003e\u003e[NH3:2].[O:1]([CH3:3])[H:4]",
      "depiction": "_static/catalog-reactions/mechanism-synepd_polar.svg"
    },
    {
      "id": "property/b97xd3",
      "task": "property",
      "name": "b97xd3",
      "title": "Grambow 2020 B97-D3/def2-mSVP activation and reaction energies",
      "description": "B97-D3/def2-mSVP activation energies and reaction enthalpies in kcal/mol, matched to Grambow b97d3.csv. The key b97xd3 is kept for byte compatibility; this table is not the omega-B97X-D3 subset. The more accurate CCSD(T)-F12 dataset on related reactions is property/rdb7.",
      "benchmark_role": "Predict activation energy and reaction enthalpy.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "grambow2020scientificdata",
        "grambow2020zenodo"
      ],
      "targets": [
        "ea",
        "dh"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_energy",
        "dh": "reaction_enthalpy"
      },
      "target_units": {
        "ea": "kcal/mol",
        "dh": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://www.nature.com/articles/s41597-020-0460-4",
        "location": "Table 1",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 16365,
      "size": 641403,
      "sha256": "33f881612842378a6cff97b2db0c99b1c4877a7e81a318129a26dd58e9702d73",
      "columns": [
        "r_id",
        "aam",
        "ea",
        "dh"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_energy"
        },
        "dh": {
          "role": "target",
          "description": "Reaction-enthalpy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "reaction_enthalpy"
        }
      },
      "sample": [
        {
          "r_id": "b97xd3_1",
          "aam": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1]1([H:7])([H:8])/[C:2](=[N:3]\\[H:9])[N:6]1[N:5]=[O:4]",
          "ea": "77.6892865680395",
          "dh": "45.5320734228033"
        },
        {
          "r_id": "b97xd3_2",
          "aam": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1]([C:2](=[N:3][O-:4])[N+:6]#[N:5])([H:7])([H:8])[H:9]",
          "ea": "45.36770964254661",
          "dh": "19.774235474077"
        },
        {
          "r_id": "b97xd3_3",
          "aam": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1](=[C:2]1[N-:3][O+:4]=[N:5][N:6]1[H:9])([H:7])[H:8]",
          "ea": "84.71303516131199",
          "dh": "54.5841969266199"
        },
        {
          "r_id": "b97xd3_4",
          "aam": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1]([C:2]#[N:3])([H:7])([H:8])[H:9].[O:4]=[N+:5]=[N-:6]",
          "ea": "24.0359817107928",
          "dh": "-15.0119969323445"
        },
        {
          "r_id": "b97xd3_5",
          "aam": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1](=[C:2]1[N:3]([H:8])[O:4][N:5]=[N:6]1)([H:7])[H:9]",
          "ea": "77.6798905175779",
          "dh": "34.3312050399503"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0,
        "dh": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 16365,
          "min": 1.5411683474541202,
          "max": 208.625129137822,
          "mean": 75.23528728131792
        },
        "dh": {
          "kind": "numeric",
          "count": 16365,
          "min": -123.337619939316,
          "max": 180.657971032461,
          "mean": 33.191247520798036
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]\u003e\u003e[C:1]1([H:7])([H:8])/[C:2](=[N:3]\\[H:9])[N:6]1[N:5]=[O:4]",
      "depiction": "_static/catalog-reactions/property-b97xd3.svg"
    },
    {
      "id": "property/cycloadd",
      "task": "property",
      "name": "cycloadd",
      "title": "Cycloaddition free energies",
      "description": "Cycloaddition activation and reaction free-energy benchmark.",
      "benchmark_role": "Predict activation and reaction free energies.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023benchmark_chemprop"
      ],
      "targets": [
        "G_act",
        "G_r"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "G_act": "activation_free_energy",
        "G_r": "reaction_free_energy"
      },
      "target_units": {
        "G_act": "kcal/mol",
        "G_r": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://www.nature.com/articles/s41597-023-01977-8",
        "location": "Data Records: activation and reaction energies in kcal/mol",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 5269,
      "size": 381702,
      "sha256": "afd03a88ef6268350f2c176b70a67396ff1902b85e6742bb2ac3ef0d9ca84004",
      "columns": [
        "r_id",
        "aam",
        "G_act",
        "G_r",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "G_act": {
          "role": "target",
          "description": "Activation free-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_free_energy"
        },
        "G_r": {
          "role": "target",
          "description": "Reaction free-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "reaction_free_energy"
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "cycloadd_1",
          "aam": "[Br:1][C:2]1([Br:3])[C:4]#[C:5][CH:6]([c:7]2[cH:8][cH:9][cH:10][cH:11][cH:12]2)[CH2:13][CH2:14][CH2:15][CH2:16]1.[CH3:17][O:18][C:19](=[O:20])[CH:21]=[NH+:22][C-:23]([CH3:24])[CH3:25]\u003e\u003e[Br:1][C:2]1([Br:3])[C:4]2=[C:5]([CH:6]([c:7]3[cH:8][cH:9][cH:10][cH:11][cH:12]3)[CH2:13][CH2:14][CH2:15][CH2:16]1)[CH:21]([C:19]([O:1…",
          "G_act": "18.48592032050216",
          "G_r": "-34.89882488702229",
          "split": "test"
        },
        {
          "r_id": "cycloadd_2",
          "aam": "[CH2:1]=[CH:2][C:3](=[O:4])[O:5][CH3:6].[CH3:7][C:8](=[O:9])[c:10]1[o:11][c:12](=[O:13])[c-:14]([C:15]#[N:16])[n+:17]1[CH3:18]\u003e\u003e[CH2:1]1[CH:2]([C:3](=[O:4])[O:5][CH3:6])[C:10]2([C:8]([CH3:7])=[O:9])[O:11][C:12](=[O:13])[C:14]1([C:15]#[N:16])[N:17]2[CH3:18]",
          "G_act": "25.561829641305923",
          "G_r": "-1.6779353886673651",
          "split": "test"
        },
        {
          "r_id": "cycloadd_3",
          "aam": "[CH3:1][C:2](=[O:3])[C:4]1([C:5]([CH3:6])=[O:7])[C:8]#[C:9][C:10]([c:11]2[cH:12][cH:13][cH:14][cH:15][cH:16]2)([c:17]2[cH:18][cH:19][cH:20][cH:21][cH:22]2)[CH2:23][CH2:24][CH2:25][CH2:26]1.[CH3:27][C-:28]([C:29]#[N:30])[NH+:31]=[CH:32][c:33]1[cH:34][cH:35][cH:36][cH:37][cH:38]1\u003e\u003e[CH3:1][C:2](=[O:3])[C:4]1([C:5]([CH3:6…",
          "G_act": "14.030178816056594",
          "G_r": "-33.221084242676426",
          "split": "test"
        },
        {
          "r_id": "cycloadd_4",
          "aam": "[CH2:12]=[N+:13]([CH3:14])[CH-:15][C:16]([CH3:17])=[O:18].[CH3:1][C:2](=[O:3])[C:4]#[C:5][c:6]1[cH:7][cH:8][cH:9][cH:10][cH:11]1\u003e\u003e[CH3:1][C:2](=[O:3])[C:4]1=[C:5]([c:6]2[cH:7][cH:8][cH:9][cH:10][cH:11]2)[CH2:12][N:13]([CH3:14])[CH:15]1[C:16]([CH3:17])=[O:18]",
          "G_act": "13.15166121999415",
          "G_r": "-37.41977214420113",
          "split": "test"
        },
        {
          "r_id": "cycloadd_5",
          "aam": "[CH3:12][O:13][C:14](=[O:15])[C:16]([C:17]([CH3:18])=[O:19])=[N+:20]([CH3:21])[CH-:22][C:23]([CH3:24])=[O:25].[CH3:1][NH:2][C:3](=[O:4])[C:5]1=[CH:6][CH:7]2[CH2:8][CH2:9][CH:10]1[CH2:11]2\u003e\u003e[CH3:1][NH:2][C:3](=[O:4])[C:5]12[CH:6]([CH:7]3[CH2:8][CH2:9][CH:10]1[CH2:11]3)[C:16]([C:14]([O:13][CH3:12])=[O:15])([C:17]([CH3:1…",
          "G_act": "24.94066893528147",
          "G_r": "-23.35427757429549",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 526,
        "train": 4216,
        "val": 527
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "G_act": 0,
        "G_r": 0,
        "split": 0
      },
      "target_summaries": {
        "G_act": {
          "kind": "numeric",
          "count": 5269,
          "min": 0.5075577346449912,
          "max": 75.79808751556827,
          "mean": 21.039692354370988
        },
        "G_r": {
          "kind": "numeric",
          "count": 5269,
          "min": -98.36847746593948,
          "max": 67.53281696419715,
          "mean": -26.829276446199252
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[Br:1][C:2]1([Br:3])[C:4]#[C:5][CH:6]([c:7]2[cH:8][cH:9][cH:10][cH:11][cH:12]2)[CH2:13][CH2:14][CH2:15][CH2:16]1.[CH3:17][O:18][C:19](=[O:20])[CH:21]=[NH+:22][C-:23]([CH3:24])[CH3:25]\u003e\u003e[Br:1][C:2]1([Br:3])[C:4]2=[C:5]([CH:6]([c:7]3[cH:8][cH:9][cH:10][cH:11][cH:12]3)[CH2:13][CH2:14][CH2:15][CH2:16]1)[CH:21]([C:19]([O:18][CH3:17])=[O:20])[NH:22][C:23]2([CH3:24])[CH3:25]",
      "depiction": "_static/catalog-reactions/property-cycloadd.svg"
    },
    {
      "id": "property/e2",
      "task": "property",
      "name": "e2",
      "title": "E2 activation energies",
      "description": "E2 reaction activation-energy benchmark.",
      "benchmark_role": "Predict activation energies for E2 reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023benchmark_chemprop"
      ],
      "targets": [
        "ea"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_energy"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250",
        "location": "Supporting Information Table S10 and source dataset descriptions",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 1264,
      "size": 31804,
      "sha256": "2b2177235aeddf06b9fa29abe9836e6a3c520ccdbd1530b9757f8e8c4c23d99e",
      "columns": [
        "r_id",
        "aam",
        "ea",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_energy"
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "e2_1",
          "aam": "[Br:1][C@:5]([C@:4]([H:3])([N:31]([H:32])[H:33])[C:41]([H:42])([H:43])[H:44])([C:11]([H:12])([H:13])[H:14])[H:21].[Cl-:2]\u003e\u003e[Br-:1].[C:4](=[C:5](/[C:11]([H:12])([H:13])[H:14])[H:21])(\\[N:31]([H:32])[H:33])[C:41]([H:42])([H:43])[H:44].[Cl:2][H:3]",
          "ea": "30.44987196670327",
          "split": "test"
        },
        {
          "r_id": "e2_2",
          "aam": "[Cl:1][C@:5]([C:4]([H:3])([H:31])[C:41]#[N:42])([N+:11]([O-:12])[O:13])[H:21].[H-:2]\u003e\u003e[C:4](=[C:5](/[N+:11]([O-:12])[O:13])[H:21])(\\[H:31])[C:41]#[N:42].[Cl-:1].[H:2][H:3]",
          "ea": "0.4355772141395291",
          "split": "test"
        },
        {
          "r_id": "e2_3",
          "aam": "[Cl:1][C@:5]([C:4]([H:3])([H:31])[C:41]#[N:42])([C:11]#[N:12])[N:21]([H:22])[H:23].[F-:2]\u003e\u003e[C:4](=[C:5](/[C:11]#[N:12])[N:21]([H:22])[H:23])(\\[H:31])[C:41]#[N:42].[Cl-:1].[F:2][H:3]",
          "ea": "3.188434392637406",
          "split": "test"
        },
        {
          "r_id": "e2_4",
          "aam": "[Br-:2].[Cl:1][C:5]([C:4]([H:3])([N:31]([H:32])[H:33])[N:41]([H:42])[H:43])([C:11]#[N:12])[C:21]#[N:22]\u003e\u003e[Br:2][H:3].[C:4](=[C:5]([C:11]#[N:12])[C:21]#[N:22])([N:31]([H:32])[H:33])[N:41]([H:42])[H:43].[Cl-:1]",
          "ea": "22.55416996196295",
          "split": "test"
        },
        {
          "r_id": "e2_5",
          "aam": "[Br:1][C:5]([C:4]([H:3])([H:31])[H:41])([N+:11]([O-:12])[O:13])[C:21]([H:22])([H:23])[H:24].[F-:2]\u003e\u003e[Br-:1].[C:4](=[C:5]([N+:11]([O-:12])[O:13])[C:21]([H:22])([H:23])[H:24])([H:31])[H:41].[F:2][H:3]",
          "ea": "8.146316858009866",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 264,
        "train": 800,
        "val": 200
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0,
        "split": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 1264,
          "min": 0.0070531104961143,
          "max": 62.1833954165985,
          "mean": 14.998874207783846
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[Br:1][C@:5]([C@:4]([H:3])([N:31]([H:32])[H:33])[C:41]([H:42])([H:43])[H:44])([C:11]([H:12])([H:13])[H:14])[H:21].[Cl-:2]\u003e\u003e[Br-:1].[C:4](=[C:5](/[C:11]([H:12])([H:13])[H:14])[H:21])(\\[N:31]([H:32])[H:33])[C:41]([H:42])([H:43])[H:44].[Cl:2][H:3]",
      "depiction": "_static/catalog-reactions/property-e2.svg"
    },
    {
      "id": "property/e2sn2",
      "task": "property",
      "name": "e2sn2",
      "title": "E2/SN2 activation energies",
      "description": "Combined E2 and SN2 activation-energy benchmark.",
      "benchmark_role": "Predict activation energies across E2 and SN2 mechanisms.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2022machine",
        "vonrudorff2020thousands"
      ],
      "targets": [
        "ea"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_energy"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.1c00975",
        "location": "Table 1",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 3625,
      "size": 79331,
      "sha256": "d3b27039841da7ea9bb18e511271fbaddfcb61d826ec1c5e31b50f71c1d3e044",
      "columns": [
        "r_id",
        "aam",
        "ea"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_energy"
        }
      },
      "sample": [
        {
          "r_id": "e2sn2_1",
          "aam": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([C:31]#[N:32])[C:41]#[N:42])([H:11])[H:21]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([C:31]#[N:32])[C:41]#[N:42])([H:11])[H:21]",
          "ea": "28.81200403800853"
        },
        {
          "r_id": "e2sn2_2",
          "aam": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([C:31]#[N:32])[H:41])([C:11]([H:12])([H:13])[H:14])[C:21]([H:22])([H:23])[H:24]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([C:31]#[N:32])[H:41])([C:11]([H:12])([H:13])[H:14])[C:21]([H:22])([H:23])[H:24]",
          "ea": "33.410337794832714"
        },
        {
          "r_id": "e2sn2_3",
          "aam": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([H:31])[C:41]#[N:42])([C:11]([H:12])([H:13])[H:14])[C:21]([H:22])([H:23])[H:24]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([H:31])[C:41]#[N:42])([C:11]([H:12])([H:13])[H:14])[C:21]([H:22])([H:23])[H:24]",
          "ea": "37.64569798608316"
        },
        {
          "r_id": "e2sn2_4",
          "aam": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([H:31])[H:41])([C:11]([H:12])([H:13])[H:14])[H:21]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([H:31])[H:41])([C:11]([H:12])([H:13])[H:14])[H:21]",
          "ea": "24.20664222186525"
        },
        {
          "r_id": "e2sn2_5",
          "aam": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([H:31])[H:41])([H:11])[C:21]([H:22])([H:23])[H:24]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([H:31])[H:41])([H:11])[C:21]([H:22])([H:23])[H:24]",
          "ea": "18.450752946948047"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 3625,
          "min": 0.0070531104961143,
          "max": 65.467572375783,
          "mean": 21.715598970300533
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[Br-:2].[Br:1][C:5]([C:4]([H:3])([C:31]#[N:32])[C:41]#[N:42])([H:11])[H:21]\u003e\u003e[Br-:1].[Br:2][C:5]([C:4]([H:3])([C:31]#[N:32])[C:41]#[N:42])([H:11])[H:21]",
      "depiction": "_static/catalog-reactions/property-e2sn2.svg"
    },
    {
      "id": "property/lograte",
      "task": "property",
      "name": "lograte",
      "title": "Reaction log rates",
      "description": "Dimensionless log10(k/k_ref) at 1000 K. Source k_ref is 1 in s^-1 for unimolecular or cm^3 mol^-1 s^-1 for bimolecular reactions; reaction order and reference units must be retained.",
      "benchmark_role": "Predict log reaction rates.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2022machine",
        "bhoorasingh2017automated"
      ],
      "targets": [
        "lograte"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "lograte": "log10_normalized_rate_constant"
      },
      "target_units": {
        "lograte": "dimensionless"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.1c00975",
        "location": "Table 1",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 778,
      "size": 20166,
      "sha256": "ca79d7de36fde44961dd093a53c999356ac9aacf3aee524eb18bf90219f120f0",
      "columns": [
        "r_id",
        "aam",
        "lograte"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "lograte": {
          "role": "target",
          "description": "Logarithmic reaction-rate target.",
          "logical_type": "number",
          "nullable": false,
          "unit": "dimensionless",
          "quantity_kind": "log10_normalized_rate_constant"
        }
      },
      "sample": [
        {
          "r_id": "lograte_1",
          "aam": "[H:1][H:2].[O:3][H:4]\u003e\u003e[H:1].[H:2][O:3][H:4]",
          "lograte": "7.492239133541649"
        },
        {
          "r_id": "lograte_2",
          "aam": "[H:1][H:2].[O:3][O:4]\u003e\u003e[H:1].[H:2][O:3][O:4]",
          "lograte": "-5.168724075342221"
        },
        {
          "r_id": "lograte_3",
          "aam": "[H:1].[H:2][O:3][O:4][H:5]\u003e\u003e[H:1][H:2].[O:3][O:4][H:5]",
          "lograte": "5.832476287767308"
        },
        {
          "r_id": "lograte_4",
          "aam": "[H:1][O:2][O:3][H:4].[O:5]\u003e\u003e[H:1][O:5].[O:2][O:3][H:4]",
          "lograte": "6.284057271143079"
        },
        {
          "r_id": "lograte_5",
          "aam": "[O:1]=[C:2]([H:3])[H:4].[O:5][O:6][C:7](=[O:8])[H:9]\u003e\u003e[H:4][O:5][O:6][C:7](=[O:8])[H:9].[O:1]=[C:2][H:3]",
          "lograte": "4.06068079069388"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "lograte": 0
      },
      "target_summaries": {
        "lograte": {
          "kind": "numeric",
          "count": 778,
          "min": -5.168724075342221,
          "max": 9.51127155766511,
          "mean": 3.3544797904521673
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[H:1][H:2].[O:3][H:4]\u003e\u003e[H:1].[H:2][O:3][H:4]",
      "depiction": "_static/catalog-reactions/property-lograte.svg"
    },
    {
      "id": "property/phosphatase",
      "task": "property",
      "name": "phosphatase",
      "title": "Phosphatase conversion",
      "description": "Source normalized phosphatase conversion as a dimensionless fraction, not yield percent. Original values and enzyme encodings are preserved.",
      "benchmark_role": "Predict phosphatase conversion.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2022machine",
        "huang2015panoramic"
      ],
      "targets": [
        "Conversion"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "Conversion": "normalized_conversion"
      },
      "target_units": {
        "Conversion": "dimensionless"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.1c00975",
        "location": "Table 1",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 33354,
      "size": 1137562,
      "sha256": "aca656158cb5b96cfa3378234641796e5becdf6647d7af0ae9f91b9e53639917",
      "columns": [
        "r_id",
        "aam",
        "Conversion",
        "onehot"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "Conversion": {
          "role": "target",
          "description": "Reaction conversion target.",
          "logical_type": "number",
          "nullable": false,
          "unit": "dimensionless",
          "quantity_kind": "normalized_conversion"
        },
        "onehot": {
          "role": "feature",
          "description": "Upstream one-hot encoded reaction context.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "phosphatase_1",
          "aam": "[CH2:1]=[C:2]([O:3][P:4](=[O:5])([OH:6])[OH:7])[C:8](=[O:9])[OH:10].[OH2:11]\u003e\u003e[CH2:1]=[C:2]([OH:3])[C:8](=[O:9])[OH:10].[P:4](=[O:5])([OH:6])([OH:7])[OH:11]",
          "Conversion": "0.0",
          "onehot": "[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …"
        },
        {
          "r_id": "phosphatase_2",
          "aam": "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]1[CH:6]([OH:7])[O:8][C@H:9]([CH2:10][O:11][P:12](=[O:13])([OH:14])[OH:15])[C@@H:16]([OH:17])[C@@H:18]1[OH:19].[OH2:20]\u003e\u003e[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]1[CH:6]([OH:7])[O:8][C@H:9]([CH2:10][OH:11])[C@@H:16]([OH:17])[C@@H:18]1[OH:19].[P:12](=[O:13])([OH:14])([OH:15])[OH:20]",
          "Conversion": "0.0",
          "onehot": "[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …"
        },
        {
          "r_id": "phosphatase_3",
          "aam": "[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]1[C@@H:6]([OH:7])[CH2:8][C:9]([OH:10])([C:11](=[O:12])[OH:13])[O:14][C@H:15]1[C@H:16]([OH:17])[C@H:18]([OH:19])[CH2:20][O:21][P:22](=[O:23])([OH:24])[OH:25].[OH2:26]\u003e\u003e[CH3:1][C:2](=[O:3])[NH:4][C@@H:5]1[C@@H:6]([OH:7])[CH2:8][C:9]([OH:10])([C:11](=[O:12])[OH:13])[O:14][C@H:15]1[C@H:16…",
          "Conversion": "0.0",
          "onehot": "[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …"
        },
        {
          "r_id": "phosphatase_4",
          "aam": "[CH3:1][C:2](=[O:3])[O:4][P:5](=[O:6])([OH:7])[OH:8].[OH2:9]\u003e\u003e[CH3:1][C:2](=[O:3])[OH:4].[P:5](=[O:6])([OH:7])([OH:8])[OH:9]",
          "Conversion": "0.0",
          "onehot": "[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …"
        },
        {
          "r_id": "phosphatase_5",
          "aam": "[CH3:1][C:2]([CH3:3])([CH2:4][O:5][P:6](=[O:7])([OH:8])[O:9][P:10](=[O:11])([OH:12])[O:13][CH2:14][C@H:15]1[O:16][C@@H:17]([n:18]2[cH:19][n:20][c:21]3[c:22]([NH2:23])[n:24][cH:25][n:26][c:27]23)[C@H:28]([OH:29])[C@@H:30]1[O:31][P:32](=[O:33])([OH:34])[OH:35])[C@@H:36]([OH:37])[C:38](=[O:39])[NH:40][CH2:41][CH2:42][C:4…",
          "Conversion": "0.0",
          "onehot": "[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "Conversion": 0,
        "onehot": 0
      },
      "target_summaries": {
        "Conversion": {
          "kind": "numeric",
          "count": 33354,
          "min": 0.0,
          "max": 1.2735,
          "mean": 0.09240154704083466
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[CH2:1]=[C:2]([O:3][P:4](=[O:5])([OH:6])[OH:7])[C:8](=[O:9])[OH:10].[OH2:11]\u003e\u003e[CH2:1]=[C:2]([OH:3])[C:8](=[O:9])[OH:10].[P:4](=[O:5])([OH:6])([OH:7])[OH:11]",
      "depiction": "_static/catalog-reactions/property-phosphatase.svg"
    },
    {
      "id": "property/rad6re",
      "task": "property",
      "name": "rad6re",
      "title": "RAD-6 reaction enthalpies",
      "description": "Forward reaction enthalpies in eV, matched to the native reactiondatabase product; do not pool numerically with kcal/mol enthalpy tables.",
      "benchmark_role": "Predict reaction enthalpy.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2022machine",
        "stocker2020machine"
      ],
      "targets": [
        "dh"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "dh": "reaction_enthalpy"
      },
      "target_units": {
        "dh": "eV"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.1c00975",
        "location": "Table 1",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 31923,
      "size": 866920,
      "sha256": "fd78145b61bf50e0267f61ae5e45681020a7de7d3fe552da26feabc3096db1d5",
      "columns": [
        "r_id",
        "aam",
        "dh"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dh": {
          "role": "target",
          "description": "Reaction-enthalpy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "eV",
          "quantity_kind": "reaction_enthalpy"
        }
      },
      "sample": [
        {
          "r_id": "rad6re_1",
          "aam": "[O:1]=[C:2][C:3]([H:4])([H:5])/[C:6]([H:7])=[C:8](\\[H:9])[O:10][H:11]\u003e\u003e[C:6]([H:7])=[C:8]([H:9])[O:10][H:11].[O:1]=[C:2]=[C:3]([H:4])[H:5]",
          "dh": "1.937744329"
        },
        {
          "r_id": "rad6re_2",
          "aam": "[H:1][O:2][C:3]([C:4]([H:5])([H:6])[H:7])([C:8]([H:9])([H:10])[H:11])[C:12]([H:13])([H:14])[H:15]\u003e\u003e[C:4]([H:5])([H:6])[H:7].[H:1][O:2][C:3]([C:8]([H:9])([H:10])[H:11])[C:12]([H:13])([H:14])[H:15]",
          "dh": "3.71908449309"
        },
        {
          "r_id": "rad6re_3",
          "aam": "[O:1]=[C:2]([H:3])[C:4]([H:5])([H:6])[C:7]([H:8])([H:9])[C:10]([H:11])[C:12]([H:13])([H:14])[H:15]\u003e\u003e[C:10]([H:11])[C:12]([H:13])([H:14])[H:15].[O:1]=[C:2]([H:3])[C:4]([H:5])([H:6])[C:7]([H:8])[H:9]",
          "dh": "4.80136300501"
        },
        {
          "r_id": "rad6re_4",
          "aam": "[H:1][O:2][C:3]([H:4])([O:5][H:6])[C:7]([C:8]([H:9])([H:10])[H:11])[C:12]([H:13])([H:14])[H:15]\u003e\u003e[H:11].[H:1][O:2][C:3]([H:4])([O:5][H:6])[C:7](=[C:8]([H:9])[H:10])[C:12]([H:13])([H:14])[H:15]",
          "dh": "1.93894117034"
        },
        {
          "r_id": "rad6re_5",
          "aam": "[C:1]=[C:2]([C:3]([H:4])([H:5])[H:6])[C@@:7]([H:8])([O:9][H:10])[C:11]([H:12])[H:13]\u003e\u003e[C:1]#[C:2][C:3]([H:4])([H:5])[H:6].[C:7]([H:8])([O:9][H:10])=[C:11]([H:12])[H:13]",
          "dh": "0.308064604389"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "dh": 0
      },
      "target_summaries": {
        "dh": {
          "kind": "numeric",
          "count": 31923,
          "min": -6.39701452,
          "max": 12.16085689,
          "mean": 3.2631598269781454
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[O:1]=[C:2][C:3]([H:4])([H:5])/[C:6]([H:7])=[C:8](\\[H:9])[O:10][H:11]\u003e\u003e[C:6]([H:7])=[C:8]([H:9])[O:10][H:11].[O:1]=[C:2]=[C:3]([H:4])[H:5]",
      "depiction": "_static/catalog-reactions/property-rad6re.svg"
    },
    {
      "id": "property/rdb7",
      "task": "property",
      "name": "rdb7",
      "title": "RDB7 CCSD(T)-F12 activation energies",
      "description": "23,852 source-derived directional barriers in kcal/mol from 11,926 CCSD(T)-F12/cc-pVDZ-F12 source records. Forward labels match dE0; reverse labels follow the published preprocessing convention dE0 minus dHrxn298. These are directional rows, not 23,852 independent transition states.",
      "benchmark_role": "Predict reaction activation energy.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023benchmark_chemprop"
      ],
      "targets": [
        "ea"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "source_derived_barrier"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250",
        "location": "Supporting Information Table S10 and source dataset descriptions",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 23852,
      "size": 640317,
      "sha256": "5980529ee8cf8ab0922df24048c69ba131d2f7ad623f5cdf9d7fb67b6466849e",
      "columns": [
        "r_id",
        "aam",
        "ea",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "source_derived_barrier"
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "rdb7_1",
          "aam": "[C:1]([C@@:2]1([C:5](=[O:6])[H:13])[C:3]([H:10])([H:11])[N:4]1[H:12])([H:7])([H:8])[H:9]\u003e\u003e[C:1]([C:5](=[O:6])[H:13])([H:7])([H:8])[H:9].[C:2]1[C:3]([H:10])([H:11])[N:4]1[H:12]",
          "ea": "78.51590999999999",
          "split": "test"
        },
        {
          "r_id": "rdb7_2",
          "aam": "[C:1]([C:5](=[O:6])[H:13])([H:7])([H:8])[H:9].[C:2]1[C:3]([H:10])([H:11])[N:4]1[H:12]\u003e\u003e[C:1]([C@@:2]1([C:5](=[O:6])[H:13])[C:3]([H:10])([H:11])[N:4]1[H:12])([H:7])([H:8])[H:9]",
          "ea": "15.395109999999988",
          "split": "test"
        },
        {
          "r_id": "rdb7_3",
          "aam": "[O:1]=[C:2]1[C:3]([H:7])([H:8])[N:4]2[C:5]([H:9])([H:10])[C@@:6]12[H:11]\u003e\u003e[O:1]=[C:2]1[C:3]([H:7])([H:8])[N+:4]2([H:10])[C-:5]([H:9])[C@@:6]12[H:11]",
          "ea": "62.61296",
          "split": "test"
        },
        {
          "r_id": "rdb7_4",
          "aam": "[O:1]=[C:2]1[C:3]([H:7])([H:8])[N+:4]2([H:10])[C-:5]([H:9])[C@@:6]12[H:11]\u003e\u003e[O:1]=[C:2]1[C:3]([H:7])([H:8])[N:4]2[C:5]([H:9])([H:10])[C@@:6]12[H:11]",
          "ea": "14.805140000000002",
          "split": "test"
        },
        {
          "r_id": "rdb7_5",
          "aam": "[C:1]([n:2]1[c:3]([H:11])[c:4]([H:12])[c:5]([N:6]([H:13])[H:14])[c:7]1[H:15])([H:8])([H:9])[H:10]\u003e\u003e[C:1]([N:2]1[C:3]([H:11])=[C-:4][C@@:5]([N:6]([H:13])[H:14])([H:12])[C+:7]1[H:15])([H:8])([H:9])[H:10]",
          "ea": "78.41803",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 2384,
        "train": 19082,
        "val": 2386
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0,
        "split": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 23852,
          "min": -9.698099999999997,
          "max": 195.59815,
          "mean": 62.35261113030354
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[C:1]([C@@:2]1([C:5](=[O:6])[H:13])[C:3]([H:10])([H:11])[N:4]1[H:12])([H:7])([H:8])[H:9]\u003e\u003e[C:1]([C:5](=[O:6])[H:13])([H:7])([H:8])[H:9].[C:2]1[C:3]([H:10])([H:11])[N:4]1[H:12]",
      "depiction": "_static/catalog-reactions/property-rdb7.svg"
    },
    {
      "id": "property/rgd1",
      "task": "property",
      "name": "rgd1",
      "title": "RGD1 activation energies",
      "description": "Large-scale reaction activation-energy benchmark.",
      "benchmark_role": "Predict activation energy at reaction-dataset scale.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023benchmark_chemprop"
      ],
      "targets": [
        "ea"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_energy"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250",
        "location": "Supporting Information Table S10 and source dataset descriptions",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 353984,
      "size": 13199958,
      "sha256": "74c5fbfd38b24409c17ddf2d8dc105ad728479df8a17b2bcf65c51a3ed8bed30",
      "columns": [
        "r_id",
        "aam",
        "ea",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_energy"
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "rgd1_1",
          "aam": "[N:3]([H:7])([H:9])[H:10].[c:1]1([H:8])[n:2][n:6][c:4]([H:11])[o:5]1\u003e\u003e[C:1]1([N:3]([H:9])[H:10])([H:8])[N:2]([H:7])[N:6]=[C:4]([H:11])[O:5]1",
          "ea": "50.56834249998744",
          "split": "test"
        },
        {
          "r_id": "rgd1_2",
          "aam": "[C:1]1([N:3]([H:9])[H:10])([H:8])[N:2]([H:7])[N:6]=[C:4]([H:11])[O:5]1\u003e\u003e[N:3]([H:7])([H:9])[H:10].[c:1]1([H:8])[n:2][n:6][c:4]([H:11])[o:5]1",
          "ea": "52.76835749996167",
          "split": "test"
        },
        {
          "r_id": "rgd1_3",
          "aam": "[C:1]([C:2]([H:12])([H:13])[H:14])([C:3]([H:15])([H:16])[H:17])(/[C:5](=[N:8]\\[H:9])[H:10])/[N:7]=[C:6](\\[C:4]([H:18])([H:19])[H:20])[H:11]\u003e\u003e[C:1]([C:2]([H:12])([H:13])[H:14])([C:3]([H:15])([H:16])[H:17])=[N+:7]=[C-:6][H:11].[C:4](/[C:5](=[N:8]\\[H:9])[H:10])([H:18])([H:19])[H:20]",
          "ea": "95.58833000003644",
          "split": "test"
        },
        {
          "r_id": "rgd1_4",
          "aam": "[C:1]([C:2]([H:12])([H:13])[H:14])([C:3]([H:15])([H:16])[H:17])=[N+:7]=[C-:6][H:11].[C:4](/[C:5](=[N:8]\\[H:9])[H:10])([H:18])([H:19])[H:20]\u003e\u003e[C:1]([C:2]([H:12])([H:13])[H:14])([C:3]([H:15])([H:16])[H:17])(/[C:5](=[N:8]\\[H:9])[H:10])/[N:7]=[C:6](\\[C:4]([H:18])([H:19])[H:20])[H:11]",
          "ea": "54.788279999998224",
          "split": "test"
        },
        {
          "r_id": "rgd1_5",
          "aam": "[C:1]([C:3]([H:17])([H:18])[H:19])([C:4]([H:20])([H:21])[H:22])([C:6]([N:5]([C:2]([H:14])([H:15])[H:16])[N:7]([H:10])[H:11])=[O:9])[N:8]([H:12])[H:13]\u003e\u003e[C:1]([C:3]([H:17])([H:18])[H:19])([C:4]([H:20])([H:21])[H:22])=[N:8][H:12].[C:2]([N:5]=[C:6]=[O:9])([H:14])([H:15])[H:16].[N:7]([H:10])([H:11])[H:13]",
          "ea": "74.43467750001176",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 35398,
        "train": 283188,
        "val": 35398
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0,
        "split": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 353984,
          "min": 0.0006274999627464,
          "max": 188.3190250000112,
          "mean": 69.99564118607707
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[N:3]([H:7])([H:9])[H:10].[c:1]1([H:8])[n:2][n:6][c:4]([H:11])[o:5]1\u003e\u003e[C:1]1([N:3]([H:9])[H:10])([H:8])[N:2]([H:7])[N:6]=[C:4]([H:11])[O:5]1",
      "depiction": "_static/catalog-reactions/property-rgd1.svg"
    },
    {
      "id": "property/sn2",
      "task": "property",
      "name": "sn2",
      "title": "SN2 activation energies",
      "description": "SN2 reaction activation-energy benchmark.",
      "benchmark_role": "Predict activation energies for SN2 reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "heid2023benchmark_chemprop"
      ],
      "targets": [
        "ea"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_energy"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250",
        "location": "Supporting Information Table S10 and source dataset descriptions",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 2361,
      "size": 58133,
      "sha256": "2e3c58220e44dbf7597088861d642378abead0048f1a6c12f99771a0719db2ac",
      "columns": [
        "r_id",
        "aam",
        "ea",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_energy"
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "sn2_1",
          "aam": "[Cl:1][C@:5]([C:4]([H:3])([H:31])[N+:41]([O-:42])[O:43])([H:11])[N:21]([H:22])[H:23].[H-:2]\u003e\u003e[Cl-:1].[H:2][C:5]([C:4]([H:3])([H:31])[N+:41]([O-:42])[O:43])([H:11])[N:21]([H:22])[H:23]",
          "ea": "13.472364795551885",
          "split": "test"
        },
        {
          "r_id": "sn2_2",
          "aam": "[Br:1][C@:5]([C:4]([H:3])([N+:31]([O-:32])[O:33])[H:41])([H:11])[C:21]([H:22])([H:23])[H:24].[H-:2]\u003e\u003e[Br-:1].[H:2][C:5]([C:4]([H:3])([N+:31]([O-:32])[O:33])[H:41])([H:11])[C:21]([H:22])([H:23])[H:24]",
          "ea": "6.882433756704662",
          "split": "test"
        },
        {
          "r_id": "sn2_3",
          "aam": "[F-:2].[F:1][C@:5]([C:4]([H:3])([H:31])[N:41]([H:42])[H:43])([N+:11]([O-:12])[O:13])[C:21]([H:22])([H:23])[H:24]\u003e\u003e[F-:1].[F:2][C@@:5]([C:4]([H:3])([H:31])[N:41]([H:42])[H:43])([N+:11]([O-:12])[O:13])[C:21]([H:22])([H:23])[H:24]",
          "ea": "25.32634163894198",
          "split": "test"
        },
        {
          "r_id": "sn2_4",
          "aam": "[Br-:2].[Br:1][C@:5]([C@:4]([H:3])([N:31]([H:32])[H:33])[N+:41]([O-:42])[O:43])([H:11])[C:21]#[N:22]\u003e\u003e[Br-:1].[Br:2][C@@:5]([C@:4]([H:3])([N:31]([H:32])[H:33])[N+:41]([O-:42])[O:43])([H:11])[C:21]#[N:22]",
          "ea": "23.147865780174666",
          "split": "test"
        },
        {
          "r_id": "sn2_5",
          "aam": "[Br-:2].[Cl:1][C@:5]([C@:4]([H:3])([C:31]#[N:32])[N:41]([H:42])[H:43])([H:11])[C:21]#[N:22]\u003e\u003e[Br:2][C@@:5]([C@:4]([H:3])([C:31]#[N:32])[N:41]([H:42])[H:43])([H:11])[C:21]#[N:22].[Cl-:1]",
          "ea": "29.979833035217208",
          "split": "test"
        }
      ],
      "split_counts": {
        "test": 561,
        "train": 1440,
        "val": 360
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "ea": 0,
        "split": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 2361,
          "min": 0.0180159348863857,
          "max": 65.467572375783,
          "mean": 25.311507525921495
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[Cl:1][C@:5]([C:4]([H:3])([H:31])[N+:41]([O-:42])[O:43])([H:11])[N:21]([H:22])[H:23].[H-:2]\u003e\u003e[Cl-:1].[H:2][C:5]([C:4]([H:3])([H:31])[N+:41]([O-:42])[O:43])([H:11])[N:21]([H:22])[H:23]",
      "depiction": "_static/catalog-reactions/property-sn2.svg"
    },
    {
      "id": "property/snar",
      "task": "property",
      "name": "snar",
      "title": "SNAr activation free energies",
      "description": "Source ea activation free-energy labels in kcal/mol inferred from experimental rate constants using the Eyring equation at source reaction temperatures; retain this interpretation separately from computed electronic or zero-point barriers.",
      "benchmark_role": "Predict source-reported SNAr activation free energies.",
      "license": "CC BY 3.0",
      "license_spdx": "CC-BY-3.0",
      "license_url": "https://creativecommons.org/licenses/by/3.0/",
      "redistribution_partition": "main",
      "citations": [
        "jorner2021machine"
      ],
      "targets": [
        "ea"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "target_kinds": {
        "ea": "activation_free_energy"
      },
      "target_units": {
        "ea": "kcal/mol"
      },
      "unit_evidence": {
        "primary_source": "https://pubs.rsc.org/en/content/articlehtml/2021/sc/d0sc04896h",
        "location": "Reaction dataset section",
        "audit": "ncs/audit/property-native-lineage.json",
        "conversion_applied": false
      },
      "rows": 503,
      "size": 5965,
      "sha256": "df8df5b8bc8b74910c7fe9960a8dd200182c5ef1bf91de906286cb71bfe60bcd",
      "columns": [
        "r_id",
        "rxn",
        "ea"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ea": {
          "role": "target",
          "description": "Activation-energy target; consult the upstream record for units.",
          "logical_type": "number",
          "nullable": false,
          "unit": "kcal/mol",
          "quantity_kind": "activation_free_energy"
        }
      },
      "sample": [
        {
          "r_id": "snar_1",
          "rxn": "O=[N+]([O-])c1ccc(Cl)c([N+](=O)[O-])c1.CCCCN\u003e\u003eCCCCNc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]",
          "ea": "20.22"
        },
        {
          "r_id": "snar_2",
          "rxn": "O=[N+]([O-])c1cccc([N+](=O)[O-])c1Cl.CCCCN\u003e\u003eCCCCNc1c([N+](=O)[O-])cccc1[N+](=O)[O-]",
          "ea": "19.9"
        },
        {
          "r_id": "snar_3",
          "rxn": "O=[N+]([O-])c1ccc(Cl)nc1.CCCCN\u003e\u003eCCCCNc1ccc([N+](=O)[O-])cn1",
          "ea": "22.08"
        },
        {
          "r_id": "snar_4",
          "rxn": "O=[N+]([O-])c1cccnc1Cl.CCCCN\u003e\u003eCCCCNc1ncccc1[N+](=O)[O-]",
          "ea": "21.8"
        },
        {
          "r_id": "snar_5",
          "rxn": "O=[N+]([O-])c1cc(C(F)(F)F)ccc1Cl.CCCCN\u003e\u003eCCCCNc1ccc(C(F)(F)F)cc1[N+](=O)[O-]",
          "ea": "23.08"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ea": 0
      },
      "target_summaries": {
        "ea": {
          "kind": "numeric",
          "count": 503,
          "min": 12.53,
          "max": 42.44,
          "mean": 21.204174950298214
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "O=[N+]([O-])c1ccc(Cl)c([N+](=O)[O-])c1.CCCCN\u003e\u003eCCCCNc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]",
      "depiction": "_static/catalog-reactions/property-snar.svg"
    },
    {
      "id": "rbl/complex",
      "task": "rbl",
      "name": "complex",
      "title": "Complex reaction rebalancing",
      "description": "Manually validated complex-transformation rebalancing benchmark.",
      "benchmark_role": "Recover balanced reactions for complex transformations and rearrangements.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "jaworski2019automatic",
        "lin2022atom"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 1748,
      "size": 54517,
      "sha256": "a2a2d887a65806fbd27596147f6209213cb3eedfbafd428370ec68586827db4c",
      "columns": [
        "r_id",
        "rxn",
        "ground_truth"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "complex_1",
          "rxn": "C=CCC(CCC(COCc1ccccc1)O[Si](C)(C)C(C)(C)C)OS(C)(=O)=O\u003e\u003eC=CCC1CCC(COCc2ccccc2)O1",
          "ground_truth": "C=CCC(CCC(COCc1ccccc1)O[Si](C)(C)C(C)(C)C)OS(C)(=O)=O.O\u003e\u003eC=CCC1CCC(COCc2ccccc2)O1.CC(C)(C)[Si](C)(C)O.CS(=O)(=O)O"
        },
        {
          "r_id": "complex_2",
          "rxn": "CCOC(=O)C=Cc1ccc(NCCCCCCCCCCCCCC[Si](C)(C)C)cc1\u003e\u003eC[Si](C)(C)CCCCCCCCCCCCCCNc1ccc(C=CC(=O)O)cc1",
          "ground_truth": "CCOC(=O)C=Cc1ccc(NCCCCCCCCCCCCCC[Si](C)(C)C)cc1.O\u003e\u003eCCO.C[Si](C)(C)CCCCCCCCCCCCCCNc1ccc(C=CC(=O)O)cc1"
        },
        {
          "r_id": "complex_3",
          "rxn": "CCOC(=O)Cc1csc(-c2ccc(C(CC)(CC)c3ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c3)cc2C)n1.O\u003e\u003eCCC(CC)(c1ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c1)c1ccc(-c2nc(CC(=O)O)cs2)c(C)c1",
          "ground_truth": "CCOC(=O)Cc1csc(-c2ccc(C(CC)(CC)c3ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c3)cc2C)n1.O\u003e\u003eCCC(CC)(c1ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c1)c1ccc(-c2nc(CC(=O)O)cs2)c(C)c1.CCO"
        },
        {
          "r_id": "complex_4",
          "rxn": "CCOC(=O)CCN(C)C(=O)c1ccc(NC(c2oc3ccc(F)cc3c2C)C(CC)CC)cc1.O\u003e\u003eCCC(CC)C(Nc1ccc(C(=O)N(C)CCC(=O)O)cc1)c1oc2ccc(F)cc2c1C",
          "ground_truth": "CCOC(=O)CCN(C)C(=O)c1ccc(NC(c2oc3ccc(F)cc3c2C)C(CC)CC)cc1.O\u003e\u003eCCC(CC)C(Nc1ccc(C(=O)N(C)CCC(=O)O)cc1)c1oc2ccc(F)cc2c1C.CCO"
        },
        {
          "r_id": "complex_5",
          "rxn": "CCOC(=O)C(=O)c1ccc(Br)s1.O\u003e\u003eO=C(O)C(=O)c1ccc(Br)s1",
          "ground_truth": "CCOC(=O)C(=O)c1ccc(Br)s1.O\u003e\u003eCCO.O=C(O)C(=O)c1ccc(Br)s1"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ground_truth": 1
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 1747,
          "unique": 1747,
          "top": [
            {
              "value": "C=CCC(CCC(COCc1ccccc1)O[Si](C)(C)C(C)(C)C)OS(C)(=O)=O.O\u003e\u003eC=CCC1CCC(COCc2ccccc2)O1.CC(C)(C)[Si](C)(C)O.CS(=O)(=O)O",
              "count": 1
            },
            {
              "value": "CCOC(=O)C=Cc1ccc(NCCCCCCCCCCCCCC[Si](C)(C)C)cc1.O\u003e\u003eCCO.C[Si](C)(C)CCCCCCCCCCCCCCNc1ccc(C=CC(=O)O)cc1",
              "count": 1
            },
            {
              "value": "CCOC(=O)Cc1csc(-c2ccc(C(CC)(CC)c3ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c3)cc2C)n1.O\u003e\u003eCCC(CC)(c1ccc(C=CC(O)(C(F)(F)F)C(F)(F)F)c(C)c1)c1ccc(-c2nc(CC(=O)O)cs2)c(C)c1.CCO",
              "count": 1
            },
            {
              "value": "CCOC(=O)CCN(C)C(=O)c1ccc(NC(c2oc3ccc(F)cc3c2C)C(CC)CC)cc1.O\u003e\u003eCCC(CC)C(Nc1ccc(C(=O)N(C)CCC(=O)O)cc1)c1oc2ccc(F)cc2c1C.CCO",
              "count": 1
            },
            {
              "value": "CCOC(=O)C(=O)c1ccc(Br)s1.O\u003e\u003eCCO.O=C(O)C(=O)c1ccc(Br)s1",
              "count": 1
            },
            {
              "value": "C=C1OC(OC)CC2OC(=O)CC12.O\u003e\u003eCO.O=C1CC2C(=O)CC(O)CC2O1",
              "count": 1
            },
            {
              "value": "CS(=O)(=O)c1ccc(C(CC2CCCC2)C(=O)Nc2ccn(Cc3cccc(C(=O)O)c3)n2)cc1Cl.O=C(Cl)C(=O)Cl\u003e\u003eCS(=O)(=O)c1ccc(C(CC2CCCC2)C(=O)Nc2ccn(Cc3cccc(C(=O)Cl)c3)n2)cc1Cl.O=C(O)C(=O)Cl",
              "count": 1
            },
            {
              "value": "CC#N.CCOC(=O)c1cccnc1\u003e\u003eCCO.N#CCC(=O)c1cccnc1",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "C=CCC(CCC(COCc1ccccc1)O[Si](C)(C)C(C)(C)C)OS(C)(=O)=O\u003e\u003eC=CCC1CCC(COCc2ccccc2)O1",
      "depiction": "_static/catalog-reactions/rbl-complex.svg"
    },
    {
      "id": "rbl/mbs",
      "task": "rbl",
      "name": "mbs",
      "title": "Missing both sides rebalancing",
      "description": "Reaction-rebalancing benchmark with species missing from both sides.",
      "benchmark_role": "Recover omitted species on both sides of a reaction.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "liu2017retrosynthetic"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 491,
      "size": 14727,
      "sha256": "d7cb14f9604328dcc86bd0ab10503d7649ff50a3d823a45cb02fb874bca1bd1d",
      "columns": [
        "r_id",
        "rxn",
        "ground_truth"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "mbs_1",
          "rxn": "COc1ccc2cc(C(C)C#N)ccc2c1Br\u003e\u003eCOc1ccc2cc(C(C)C#N)ccc2c1",
          "ground_truth": "COc1ccc2cc(C(C)C#N)ccc2c1Br.[H].[H]\u003e\u003eCOc1ccc2cc(C(C)C#N)ccc2c1.Br"
        },
        {
          "r_id": "mbs_2",
          "rxn": "CC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2Cl)cc(C(=O)Nc2ccn(C(C)C)n2)c1\u003e\u003eCC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2)cc(C(=O)Nc2ccn(C(C)C)n2)c1",
          "ground_truth": "CC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2Cl)cc(C(=O)Nc2ccn(C(C)C)n2)c1.[H].[H]\u003e\u003eCC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2)cc(C(=O)Nc2ccn(C(C)C)n2)c1.Cl"
        },
        {
          "r_id": "mbs_3",
          "rxn": "CC(C)N1Cc2c(NCc3cnc4ccccc4c3)nc(Cl)nc2C1=O\u003e\u003eCC(C)N1Cc2c(NCc3cnc4ccccc4c3)ncnc2C1=O",
          "ground_truth": "CC(C)N1Cc2c(NCc3cnc4ccccc4c3)nc(Cl)nc2C1=O.[H].[H]\u003e\u003eCC(C)N1Cc2c(NCc3cnc4ccccc4c3)ncnc2C1=O.Cl"
        },
        {
          "r_id": "mbs_4",
          "rxn": "O=C1Nc2ccc3ccccc3c2CCC1(Cl)Cl\u003e\u003eO=C1Nc2ccc3ccccc3c2CCC1Cl",
          "ground_truth": "O=C1Nc2ccc3ccccc3c2CCC1(Cl)Cl.[H].[H]\u003e\u003eO=C1Nc2ccc3ccccc3c2CCC1Cl.Cl"
        },
        {
          "r_id": "mbs_5",
          "rxn": "CC(C)Oc1ccccc1CCl.O=C(c1ccccc1)C1CN(Cc2ccccc2)CCO1\u003e\u003eCC(C)Oc1ccccc1CC(O)(c1ccccc1)C1CN(Cc2ccccc2)CCO1",
          "ground_truth": "CC(C)Oc1ccccc1CCl.O=C(c1ccccc1)C1CN(Cc2ccccc2)CCO1.[H].[H]\u003e\u003eCC(C)Oc1ccccc1CC(O)(c1ccccc1)C1CN(Cc2ccccc2)CCO1.Cl"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ground_truth": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 491,
          "unique": 491,
          "top": [
            {
              "value": "COc1ccc2cc(C(C)C#N)ccc2c1Br.[H].[H]\u003e\u003eCOc1ccc2cc(C(C)C#N)ccc2c1.Br",
              "count": 1
            },
            {
              "value": "CC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2Cl)cc(C(=O)Nc2ccn(C(C)C)n2)c1.[H].[H]\u003e\u003eCC(CO)Oc1cc(Oc2ccc(C(=O)N3CCC3)cc2)cc(C(=O)Nc2ccn(C(C)C)n2)c1.Cl",
              "count": 1
            },
            {
              "value": "CC(C)N1Cc2c(NCc3cnc4ccccc4c3)nc(Cl)nc2C1=O.[H].[H]\u003e\u003eCC(C)N1Cc2c(NCc3cnc4ccccc4c3)ncnc2C1=O.Cl",
              "count": 1
            },
            {
              "value": "O=C1Nc2ccc3ccccc3c2CCC1(Cl)Cl.[H].[H]\u003e\u003eO=C1Nc2ccc3ccccc3c2CCC1Cl.Cl",
              "count": 1
            },
            {
              "value": "CC(C)Oc1ccccc1CCl.O=C(c1ccccc1)C1CN(Cc2ccccc2)CCO1.[H].[H]\u003e\u003eCC(C)Oc1ccccc1CC(O)(c1ccccc1)C1CN(Cc2ccccc2)CCO1.Cl",
              "count": 1
            },
            {
              "value": "COC1CC2CC(N=[N+]=[N-])CC2C1.[H].[H]\u003e\u003eCOC1CC2CC(N)CC2C1.N#N",
              "count": 1
            },
            {
              "value": "CC(=O)Nc1nc(CCc2ccc(CC(=O)CN=[N+]=[N-])cc2)cs1.[H].[H]\u003e\u003eCC(=O)Nc1nc(CCc2ccc(CC(=O)CN)cc2)cs1.N#N",
              "count": 1
            },
            {
              "value": "COCCn1cc(C(=O)N2CCC(c3cc(CNC(=O)C(F)(F)F)ccc3F)CC2)c2cc(Cl)cc(C)c21.O\u003e\u003eCOCCn1cc(C(=O)N2CCC(c3cc(CN)ccc3F)CC2)c2cc(Cl)cc(C)c21.O=C(O)C(F)(F)F",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "COc1ccc2cc(C(C)C#N)ccc2c1Br\u003e\u003eCOc1ccc2cc(C(C)C#N)ccc2c1",
      "depiction": "_static/catalog-reactions/rbl-mbs.svg"
    },
    {
      "id": "rbl/mnc",
      "task": "rbl",
      "name": "mnc",
      "title": "Missing non-carbon rebalancing",
      "description": "Reaction-rebalancing benchmark with missing non-carbon species.",
      "benchmark_role": "Recover omitted non-carbon species.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "liu2017retrosynthetic"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 33147,
      "size": 1090524,
      "sha256": "ed66cd15303b63fd9e0e6ea0f0ad396bada423a36d5f290dec5ee7cdf447c6cf",
      "columns": [
        "r_id",
        "rxn",
        "ground_truth"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "mnc_1",
          "rxn": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1",
          "ground_truth": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1.O"
        },
        {
          "r_id": "mnc_2",
          "rxn": "CCNCC.Cc1nc(-c2ccc(C=O)cc2)sc1COc1ccc(C(CC(=O)N2C(=O)OCC2Cc2ccccc2)c2ccon2)cc1\u003e\u003eCCN(CC)Cc1ccc(-c2nc(C)c(COc3ccc(C(CC(=O)N4C(=O)OCC4Cc4ccccc4)c4ccon4)cc3)s2)cc1",
          "ground_truth": "CCNCC.Cc1nc(-c2ccc(C=O)cc2)sc1COc1ccc(C(CC(=O)N2C(=O)OCC2Cc2ccccc2)c2ccon2)cc1.[H][H]\u003e\u003eCCN(CC)Cc1ccc(-c2nc(C)c(COc3ccc(C(CC(=O)N4C(=O)OCC4Cc4ccccc4)c4ccon4)cc3)s2)cc1.O"
        },
        {
          "r_id": "mnc_3",
          "rxn": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CNC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O=C(CF)CF\u003e\u003eCC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CN(C(CF)CF)C5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1",
          "ground_truth": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CNC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O=C(CF)CF.[H][H]\u003e\u003eCC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CN(C(CF)CF)C5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O"
        },
        {
          "r_id": "mnc_4",
          "rxn": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1",
          "ground_truth": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1.Cl"
        },
        {
          "r_id": "mnc_5",
          "rxn": "Cn1cnc(-c2cc(C#N)ccn2)c1Br.OB(O)c1ccc(-n2cccn2)cc1\u003e\u003eCn1cnc(-c2cc(C#N)ccn2)c1-c1ccc(-n2cccn2)cc1",
          "ground_truth": "Cn1cnc(-c2cc(C#N)ccn2)c1Br.OB(O)c1ccc(-n2cccn2)cc1\u003e\u003eCn1cnc(-c2cc(C#N)ccn2)c1-c1ccc(-n2cccn2)cc1.B(O)(O)Br"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ground_truth": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 33147,
          "unique": 33147,
          "top": [
            {
              "value": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1.O",
              "count": 1
            },
            {
              "value": "CCNCC.Cc1nc(-c2ccc(C=O)cc2)sc1COc1ccc(C(CC(=O)N2C(=O)OCC2Cc2ccccc2)c2ccon2)cc1.[H][H]\u003e\u003eCCN(CC)Cc1ccc(-c2nc(C)c(COc3ccc(C(CC(=O)N4C(=O)OCC4Cc4ccccc4)c4ccon4)cc3)s2)cc1.O",
              "count": 1
            },
            {
              "value": "CC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CNC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O=C(CF)CF.[H][H]\u003e\u003eCC1(C)CCC(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CN(C(CF)CF)C5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)=C(c2ccc(Cl)cc2)C1.O",
              "count": 1
            },
            {
              "value": "CCOc1ccc(Oc2ncnc3c2cnn3C2CCNCC2)c(F)c1.O=C(Cl)OC1CCCC1\u003e\u003eCCOc1ccc(Oc2ncnc3c2cnn3C2CCN(C(=O)OC3CCCC3)CC2)c(F)c1.Cl",
              "count": 1
            },
            {
              "value": "Cn1cnc(-c2cc(C#N)ccn2)c1Br.OB(O)c1ccc(-n2cccn2)cc1\u003e\u003eCn1cnc(-c2cc(C#N)ccn2)c1-c1ccc(-n2cccn2)cc1.B(O)(O)Br",
              "count": 1
            },
            {
              "value": "COc1ccc(C(=O)Cc2c(Cl)c[n+]([O-])cc2Cl)c2c1OC1(CCCC1)O2.[H][H]\u003e\u003eCOc1ccc(C(O)Cc2c(Cl)c[n+]([O-])cc2Cl)c2c1OC1(CCCC1)O2",
              "count": 1
            },
            {
              "value": "CC(C)(C)OC(=O)NN.O=C(O)c1ccc(Br)cc1Cl\u003e\u003eCC(C)(C)OC(=O)NNC(=O)c1ccc(Br)cc1Cl.O",
              "count": 1
            },
            {
              "value": "CCOP(=O)(CO)OCC.Nc1ncnc2c1nc(CBr)n2CCc1ccccc1\u003e\u003eCCOP(=O)(COCc1nc2c(N)ncnc2n1CCc1ccccc1)OCC.Br",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "Nc1cccc2cnccc12.O=C(O)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1\u003e\u003eO=C(Nc1cccc2cnccc12)c1cc([N+](=O)[O-])c(Sc2c(Cl)cncc2Cl)s1",
      "depiction": "_static/catalog-reactions/rbl-mnc.svg"
    },
    {
      "id": "rbl/mos",
      "task": "rbl",
      "name": "mos",
      "title": "Missing one side rebalancing",
      "description": "Reaction-rebalancing benchmark with species missing from one side.",
      "benchmark_role": "Recover omitted species on one side of a reaction.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "liu2017retrosynthetic"
      ],
      "targets": [
        "ground_truth"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 12781,
      "size": 452394,
      "sha256": "d8c6d663ad21cafba9dc64259ba435924926305af2b87a785795c289da39fc31",
      "columns": [
        "r_id",
        "rxn",
        "ground_truth"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "ground_truth": {
          "role": "reference",
          "description": "Curated reference reaction or atom mapping.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "mos_1",
          "rxn": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O",
          "ground_truth": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1"
        },
        {
          "r_id": "mos_2",
          "rxn": "CC1(C)OB(c2ccc(OCc3ccc4ccccc4n3)cc2)OC1(C)C.N#Cc1ccc(OC2CCCCO2)c(Br)c1\u003e\u003eN#Cc1ccc(OC2CCCCO2)c(-c2ccc(OCc3ccc4ccccc4n3)cc2)c1",
          "ground_truth": "CC1(C)OB(c2ccc(OCc3ccc4ccccc4n3)cc2)OC1(C)C.N#Cc1ccc(OC2CCCCO2)c(Br)c1\u003e\u003eN#Cc1ccc(OC2CCCCO2)c(-c2ccc(OCc3ccc4ccccc4n3)cc2)c1.CC1(C)OB(Br)OC1(C)C"
        },
        {
          "r_id": "mos_3",
          "rxn": "CC(C)(C)OC(=O)CONC(=O)NCc1cccc2ccccc12\u003e\u003eO=C(O)CONC(=O)NCc1cccc2ccccc12",
          "ground_truth": "CC(C)(C)OC(=O)CONC(=O)NCc1cccc2ccccc12.O\u003e\u003eO=C(O)CONC(=O)NCc1cccc2ccccc12.CC(C)(C)O"
        },
        {
          "r_id": "mos_4",
          "rxn": "CCOC(=O)c1nnn(Cc2ccc(OC)cc2)c1C(=O)c1ccc(OC)c(OC)c1\u003e\u003eCCOC(=O)c1nn[nH]c1C(=O)c1ccc(OC)c(OC)c1",
          "ground_truth": "CCOC(=O)c1nnn(Cc2ccc(OC)cc2)c1C(=O)c1ccc(OC)c(OC)c1.O\u003e\u003eCCOC(=O)c1nn[nH]c1C(=O)c1ccc(OC)c(OC)c1.COc1ccc(CO)cc1"
        },
        {
          "r_id": "mos_5",
          "rxn": "COc1ccc(-c2nn(C(C)C)c3c(Cl)cccc23)cc1\u003e\u003eCC(C)n1nc(-c2ccc(O)cc2)c2cccc(Cl)c21",
          "ground_truth": "COc1ccc(-c2nn(C(C)C)c3c(Cl)cccc23)cc1.I\u003e\u003eCC(C)n1nc(-c2ccc(O)cc2)c2cccc(Cl)c21.CI"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "ground_truth": 0
      },
      "target_summaries": {
        "ground_truth": {
          "kind": "categorical",
          "count": 12781,
          "unique": 12781,
          "top": [
            {
              "value": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O.O=C(O)OCc1ccccc1",
              "count": 1
            },
            {
              "value": "CC1(C)OB(c2ccc(OCc3ccc4ccccc4n3)cc2)OC1(C)C.N#Cc1ccc(OC2CCCCO2)c(Br)c1\u003e\u003eN#Cc1ccc(OC2CCCCO2)c(-c2ccc(OCc3ccc4ccccc4n3)cc2)c1.CC1(C)OB(Br)OC1(C)C",
              "count": 1
            },
            {
              "value": "CC(C)(C)OC(=O)CONC(=O)NCc1cccc2ccccc12.O\u003e\u003eO=C(O)CONC(=O)NCc1cccc2ccccc12.CC(C)(C)O",
              "count": 1
            },
            {
              "value": "CCOC(=O)c1nnn(Cc2ccc(OC)cc2)c1C(=O)c1ccc(OC)c(OC)c1.O\u003e\u003eCCOC(=O)c1nn[nH]c1C(=O)c1ccc(OC)c(OC)c1.COc1ccc(CO)cc1",
              "count": 1
            },
            {
              "value": "COc1ccc(-c2nn(C(C)C)c3c(Cl)cccc23)cc1.I\u003e\u003eCC(C)n1nc(-c2ccc(O)cc2)c2cccc(Cl)c21.CI",
              "count": 1
            },
            {
              "value": "CCN(c1nc(F)ccc1NC(C)C)C1CCN(Cc2ccccc2)CC1.O\u003e\u003eCCN(c1nc(F)ccc1NC(C)C)C1CCNCC1.OCc1ccccc1",
              "count": 1
            },
            {
              "value": "C[Si](C)(C)C#Cc1coc2ccc(C(=O)NC3CN4CCC3CC4)cc12.O\u003e\u003eC#Cc1coc2ccc(C(=O)NC3CN4CCC3CC4)cc12.C[Si](C)(C)O",
              "count": 1
            },
            {
              "value": "COC(=O)C(CC1CCCC1)n1ncc(Oc2ccccc2C(C)=O)cc1=O.O\u003e\u003eCC(=O)c1ccccc1Oc1cnn(C(CC2CCCC2)C(=O)O)c(=O)c1.CO",
              "count": 1
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "COC(=O)C(CCCCNC(=O)OCc1ccccc1)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O\u003e\u003eCOC(=O)C(CCCCN)NC(=O)Nc1cc(OC)cc(C(C)(C)C)c1O",
      "depiction": "_static/catalog-reactions/rbl-mos.svg"
    },
    {
      "id": "selectivity/hitea_chiral_resolution",
      "task": "selectivity",
      "name": "hitea_chiral_resolution",
      "title": "HiTEA chiral-resolution enantiomeric excess",
      "description": "Fifty chiral salt-resolution experiments with positive reported product yield and signed product ee measured by chiral SFC-MS; zero-reported-yield rows are excluded rather than labeled as racemic.",
      "benchmark_role": "Predict signed experimental product enantiomeric excess from substrate and resolution conditions while preserving the unresolved favored-enantiomer convention.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "kingsmith2024reactome"
      ],
      "targets": [
        "selectivity_value"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 50,
      "size": 5842,
      "sha256": "deffeb88f4a3d9e1f1ea98ece7cdcda2f42ba8edaae899771df2aab5f1ddd8b7",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "substrate_smiles",
        "canonical_substrate_smiles",
        "reactants",
        "products",
        "candidate_site_indices",
        "observed_site_indices",
        "observed_site_count",
        "site_index_basis",
        "selectivity_value",
        "selectivity_type",
        "selectivity_unit",
        "selectivity_sign_convention",
        "stereochemistry_complete",
        "reported_yield_pct",
        "measurement_method",
        "temperature_c",
        "time_hours",
        "solvent",
        "reagents",
        "reaction_class",
        "screen_id",
        "reference",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "conditions_json",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "substrate_smiles": {
          "role": "feature",
          "description": "Upstream substrate representation; atom indices refer to this string when site labels are supplied.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_substrate_smiles": {
          "role": "feature",
          "description": "Canonical substrate for identity grouping; upstream site indices retain their original namespace.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "candidate_site_indices": {
          "role": "feature",
          "description": "Semicolon-separated zero-based candidate atom indices in the upstream substrate SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "observed_site_indices": {
          "role": "target",
          "description": "Semicolon-separated experimentally observed reactive atom indices in the upstream substrate SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "observed_site_count": {
          "role": "summary",
          "description": "Number of experimentally observed reactive sites in the record.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "site_index_basis": {
          "role": "provenance",
          "description": "Explicit convention defining which molecular representation and index origin the site labels use.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_value": {
          "role": "target",
          "description": "Quantitative selectivity measurement retained without changing its upstream sign convention.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_type": {
          "role": "provenance",
          "description": "Selectivity target class such as enantiomeric excess or an observed regioselective site set.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_unit": {
          "role": "provenance",
          "description": "Source target unit, including percent ee or an atom-site index.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_sign_convention": {
          "role": "provenance",
          "description": "Source sign convention, or not applicable for site labels.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "stereochemistry_complete": {
          "role": "quality",
          "description": "Whether the structure and measurement identify the favored stereoisomer completely.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reported_yield_pct": {
          "role": "context",
          "description": "Optional experimental yield or recovery retained as context rather than as the selectivity target.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "measurement_method": {
          "role": "provenance",
          "description": "Experimental or analytical method used to determine the yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "solvent": {
          "role": "feature",
          "description": "Solvent or solvent mixture reported for the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_class": {
          "role": "provenance",
          "description": "Upstream reaction class or campaign label.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "screen_id": {
          "role": "provenance",
          "description": "Identifier of the upstream high-throughput experiment screen.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reference": {
          "role": "provenance",
          "description": "Literature reference, patent identifier, or upstream accession.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "hitea_chiral_resolution:RKB-04031719",
          "dataset": "hitea_chiral_resolution",
          "source_record_id": "RKB-04031719",
          "source_index": "36176",
          "raw_reaction_smiles": "\u003e\u003eCC(N[C@H](c1ccccc1)C)CC(F)(F)F",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "canonical_substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "reactants": "",
          "products": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "candidate_site_indices": "",
          "observed_site_indices": "",
          "observed_site_count": "",
          "site_index_basis": "",
          "selectivity_value": "-62.92452347",
          "selectivity_type": "enantiomeric_excess",
          "selectivity_unit": "percent_ee",
          "selectivity_sign_convention": "upstream_signed_product_ee_favored_enantiomer_undefined",
          "stereochemistry_complete": "false",
          "reported_yield_pct": "62",
          "measurement_method": "chiral SFC-MS",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "MEK",
          "reagents": "Ethane(SO3H)2",
          "reaction_class": "chiral salt resolution",
          "screen_id": "SCRN_253",
          "reference": "10.1038/s41557-023-01393-w",
          "citation": "King-Smith et al., Nature Chemistry (2024)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv at commit ccc8cce274e70429498be829dd3bc57754f62265",
          "duplicate_group": "experiment:792e2351cf1e9bb3aa75356a5bf196550be3194d1d46ac6b67786f59a2cd6360",
          "chemical_split_group": "substrate:22c95f37f5667f2a1906b0f4445adc28f9cd23904397bd1b959c524b5b699d8c",
          "conditions_json": "{\"reagent_1\":\"Ethane(SO3H)2\",\"solvent\":\"MEK\",\"temperature_c\":\"25\",\"time_hours\":\"18\"}",
          "source_metadata_json": "{\"dataset_entry_number\":\"6071\",\"notebook_id\":\"00119131-2833\",\"product_ee_raw\":\"-62.92452347\",\"product_id\":\"PF-07207009\",\"reported_yield_raw\":\"62\"}"
        },
        {
          "sample_id": "hitea_chiral_resolution:RKB-04031720",
          "dataset": "hitea_chiral_resolution",
          "source_record_id": "RKB-04031720",
          "source_index": "36177",
          "raw_reaction_smiles": "\u003e\u003eCC(N[C@H](c1ccccc1)C)CC(F)(F)F",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "canonical_substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "reactants": "",
          "products": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "candidate_site_indices": "",
          "observed_site_indices": "",
          "observed_site_count": "",
          "site_index_basis": "",
          "selectivity_value": "-70.10124651",
          "selectivity_type": "enantiomeric_excess",
          "selectivity_unit": "percent_ee",
          "selectivity_sign_convention": "upstream_signed_product_ee_favored_enantiomer_undefined",
          "stereochemistry_complete": "false",
          "reported_yield_pct": "49",
          "measurement_method": "chiral SFC-MS",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "Acetone",
          "reagents": "HCl",
          "reaction_class": "chiral salt resolution",
          "screen_id": "SCRN_253",
          "reference": "10.1038/s41557-023-01393-w",
          "citation": "King-Smith et al., Nature Chemistry (2024)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv at commit ccc8cce274e70429498be829dd3bc57754f62265",
          "duplicate_group": "experiment:0e30d436671b924b54bec561cce850718c9f6c20d5e1ce4b88ccf8bafda1854f",
          "chemical_split_group": "substrate:22c95f37f5667f2a1906b0f4445adc28f9cd23904397bd1b959c524b5b699d8c",
          "conditions_json": "{\"reagent_1\":\"HCl\",\"solvent\":\"Acetone\",\"temperature_c\":\"25\",\"time_hours\":\"18\"}",
          "source_metadata_json": "{\"dataset_entry_number\":\"9000\",\"notebook_id\":\"00119131-2833\",\"product_ee_raw\":\"-70.10124651\",\"product_id\":\"PF-07207009\",\"reported_yield_raw\":\"49\"}"
        },
        {
          "sample_id": "hitea_chiral_resolution:RKB-04031723",
          "dataset": "hitea_chiral_resolution",
          "source_record_id": "RKB-04031723",
          "source_index": "36180",
          "raw_reaction_smiles": "\u003e\u003eCC(N[C@H](c1ccccc1)C)CC(F)(F)F",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "canonical_substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "reactants": "",
          "products": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "candidate_site_indices": "",
          "observed_site_indices": "",
          "observed_site_count": "",
          "site_index_basis": "",
          "selectivity_value": "-47.42188887",
          "selectivity_type": "enantiomeric_excess",
          "selectivity_unit": "percent_ee",
          "selectivity_sign_convention": "upstream_signed_product_ee_favored_enantiomer_undefined",
          "stereochemistry_complete": "false",
          "reported_yield_pct": "32",
          "measurement_method": "chiral SFC-MS",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "IPA",
          "reagents": "H3PO4",
          "reaction_class": "chiral salt resolution",
          "screen_id": "SCRN_253",
          "reference": "10.1038/s41557-023-01393-w",
          "citation": "King-Smith et al., Nature Chemistry (2024)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv at commit ccc8cce274e70429498be829dd3bc57754f62265",
          "duplicate_group": "experiment:1a490c47ecbf473d203623ba6cb62c61b57202ed06ba88223bc3c459d2874b7f",
          "chemical_split_group": "substrate:22c95f37f5667f2a1906b0f4445adc28f9cd23904397bd1b959c524b5b699d8c",
          "conditions_json": "{\"reagent_1\":\"H3PO4\",\"solvent\":\"IPA\",\"temperature_c\":\"25\",\"time_hours\":\"18\"}",
          "source_metadata_json": "{\"dataset_entry_number\":\"12104\",\"notebook_id\":\"00119131-2833\",\"product_ee_raw\":\"-47.42188887\",\"product_id\":\"PF-07207009\",\"reported_yield_raw\":\"32\"}"
        },
        {
          "sample_id": "hitea_chiral_resolution:RKB-04031725",
          "dataset": "hitea_chiral_resolution",
          "source_record_id": "RKB-04031725",
          "source_index": "36182",
          "raw_reaction_smiles": "\u003e\u003eCC(N[C@H](c1ccccc1)C)CC(F)(F)F",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "canonical_substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "reactants": "",
          "products": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "candidate_site_indices": "",
          "observed_site_indices": "",
          "observed_site_count": "",
          "site_index_basis": "",
          "selectivity_value": "-50.93871257",
          "selectivity_type": "enantiomeric_excess",
          "selectivity_unit": "percent_ee",
          "selectivity_sign_convention": "upstream_signed_product_ee_favored_enantiomer_undefined",
          "stereochemistry_complete": "false",
          "reported_yield_pct": "44",
          "measurement_method": "chiral SFC-MS",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "IPA",
          "reagents": "Ethane(SO3H)2",
          "reaction_class": "chiral salt resolution",
          "screen_id": "SCRN_253",
          "reference": "10.1038/s41557-023-01393-w",
          "citation": "King-Smith et al., Nature Chemistry (2024)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv at commit ccc8cce274e70429498be829dd3bc57754f62265",
          "duplicate_group": "experiment:0e9a08f130980b345a795e2cbaaa2bcdcb61e23b736b2bc57386ce003d7f3f24",
          "chemical_split_group": "substrate:22c95f37f5667f2a1906b0f4445adc28f9cd23904397bd1b959c524b5b699d8c",
          "conditions_json": "{\"reagent_1\":\"Ethane(SO3H)2\",\"solvent\":\"IPA\",\"temperature_c\":\"25\",\"time_hours\":\"18\"}",
          "source_metadata_json": "{\"dataset_entry_number\":\"9593\",\"notebook_id\":\"00119131-2833\",\"product_ee_raw\":\"-50.93871257\",\"product_id\":\"PF-07207009\",\"reported_yield_raw\":\"44\"}"
        },
        {
          "sample_id": "hitea_chiral_resolution:RKB-04031726",
          "dataset": "hitea_chiral_resolution",
          "source_record_id": "RKB-04031726",
          "source_index": "36183",
          "raw_reaction_smiles": "\u003e\u003eCC(N[C@H](c1ccccc1)C)CC(F)(F)F",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "canonical_substrate_smiles": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "reactants": "",
          "products": "CC(CC(F)(F)F)N[C@@H](C)c1ccccc1",
          "candidate_site_indices": "",
          "observed_site_indices": "",
          "observed_site_count": "",
          "site_index_basis": "",
          "selectivity_value": "-47.17696829",
          "selectivity_type": "enantiomeric_excess",
          "selectivity_unit": "percent_ee",
          "selectivity_sign_convention": "upstream_signed_product_ee_favored_enantiomer_undefined",
          "stereochemistry_complete": "false",
          "reported_yield_pct": "33",
          "measurement_method": "chiral SFC-MS",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "MeCN",
          "reagents": "Ethane(SO3H)2",
          "reaction_class": "chiral salt resolution",
          "screen_id": "SCRN_253",
          "reference": "10.1038/s41557-023-01393-w",
          "citation": "King-Smith et al., Nature Chemistry (2024)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv at commit ccc8cce274e70429498be829dd3bc57754f62265",
          "duplicate_group": "experiment:e7db060ecbcb28b041cc685e3c1df2e3a44ffa7537909c5103abc935e913cdfb",
          "chemical_split_group": "substrate:22c95f37f5667f2a1906b0f4445adc28f9cd23904397bd1b959c524b5b699d8c",
          "conditions_json": "{\"reagent_1\":\"Ethane(SO3H)2\",\"solvent\":\"MeCN\",\"temperature_c\":\"25\",\"time_hours\":\"18\"}",
          "source_metadata_json": "{\"dataset_entry_number\":\"11927\",\"notebook_id\":\"00119131-2833\",\"product_ee_raw\":\"-47.17696829\",\"product_id\":\"PF-07207009\",\"reported_yield_raw\":\"33\"}"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 0,
        "reaction_smiles": 17,
        "canonical_reaction_smiles": 17,
        "substrate_smiles": 0,
        "canonical_substrate_smiles": 0,
        "reactants": 17,
        "products": 0,
        "candidate_site_indices": 50,
        "observed_site_indices": 50,
        "observed_site_count": 50,
        "site_index_basis": 50,
        "selectivity_value": 0,
        "selectivity_type": 0,
        "selectivity_unit": 0,
        "selectivity_sign_convention": 0,
        "stereochemistry_complete": 0,
        "reported_yield_pct": 0,
        "measurement_method": 0,
        "temperature_c": 0,
        "time_hours": 0,
        "solvent": 0,
        "reagents": 33,
        "reaction_class": 0,
        "screen_id": 0,
        "reference": 0,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "conditions_json": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "selectivity_value": {
          "kind": "numeric",
          "count": 50,
          "min": -72.35257077,
          "max": 99.42696816,
          "mean": 6.3207122068
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "CC(C)(N)C(=O)N1CC[C@](C)(N2CCc3c(-c4cnc(N)nc4)nc(N4CCOCC4)nc32)C1.O=S(=O)(O)O\u003e\u003eCC(C)(N)C(=O)N1CC[C@](C)(N2CCc3c(-c4cnc(N)nc4)nc(N4CCOCC4)nc32)C1",
      "depiction": "_static/catalog-reactions/selectivity-hitea_chiral_resolution.svg"
    },
    {
      "id": "selectivity/regiosqm_eas",
      "task": "selectivity",
      "name": "regiosqm_eas",
      "title": "RegioSQM experimental EAS sites",
      "description": "Literature-curated electrophilic aromatic substitution substrates with 604 experimentally observed aromatic C-H reaction sites across 535 records.",
      "benchmark_role": "Predict the set of experimentally observed regioselective EAS atom sites using the zero-based atom order of the upstream substrate SMILES.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "kromann2018regiosqm"
      ],
      "targets": [
        "observed_site_indices"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 535,
      "size": 75109,
      "sha256": "c156301e943612c5b04db9216e5fa0c173539c966933bcd489e87d7691acd9ae",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "substrate_smiles",
        "canonical_substrate_smiles",
        "reactants",
        "products",
        "candidate_site_indices",
        "observed_site_indices",
        "observed_site_count",
        "site_index_basis",
        "selectivity_value",
        "selectivity_type",
        "selectivity_unit",
        "selectivity_sign_convention",
        "stereochemistry_complete",
        "reported_yield_pct",
        "measurement_method",
        "temperature_c",
        "time_hours",
        "solvent",
        "reagents",
        "reaction_class",
        "screen_id",
        "reference",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "conditions_json",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "substrate_smiles": {
          "role": "feature",
          "description": "Upstream substrate representation; atom indices refer to this string when site labels are supplied.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_substrate_smiles": {
          "role": "feature",
          "description": "Canonical substrate for identity grouping; upstream site indices retain their original namespace.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "candidate_site_indices": {
          "role": "feature",
          "description": "Semicolon-separated zero-based candidate atom indices in the upstream substrate SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "observed_site_indices": {
          "role": "target",
          "description": "Semicolon-separated experimentally observed reactive atom indices in the upstream substrate SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "observed_site_count": {
          "role": "summary",
          "description": "Number of experimentally observed reactive sites in the record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "site_index_basis": {
          "role": "provenance",
          "description": "Explicit convention defining which molecular representation and index origin the site labels use.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_value": {
          "role": "target",
          "description": "Quantitative selectivity measurement retained without changing its upstream sign convention.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_type": {
          "role": "provenance",
          "description": "Selectivity target class such as enantiomeric excess or an observed regioselective site set.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_unit": {
          "role": "provenance",
          "description": "Source target unit, including percent ee or an atom-site index.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity_sign_convention": {
          "role": "provenance",
          "description": "Source sign convention, or not applicable for site labels.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "stereochemistry_complete": {
          "role": "quality",
          "description": "Whether the structure and measurement identify the favored stereoisomer completely.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reported_yield_pct": {
          "role": "context",
          "description": "Optional experimental yield or recovery retained as context rather than as the selectivity target.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "measurement_method": {
          "role": "provenance",
          "description": "Experimental or analytical method used to determine the yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent": {
          "role": "feature",
          "description": "Solvent or solvent mixture reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_class": {
          "role": "provenance",
          "description": "Upstream reaction class or campaign label.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "screen_id": {
          "role": "provenance",
          "description": "Identifier of the upstream high-throughput experiment screen.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reference": {
          "role": "provenance",
          "description": "Literature reference, patent identifier, or upstream accession.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "regiosqm_eas:comp1",
          "dataset": "regiosqm_eas",
          "source_record_id": "comp1",
          "source_index": "0",
          "raw_reaction_smiles": "",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "n1ccc[nH]1",
          "canonical_substrate_smiles": "c1cn[nH]c1",
          "reactants": "",
          "products": "",
          "candidate_site_indices": "1;2;3",
          "observed_site_indices": "2",
          "observed_site_count": "1",
          "site_index_basis": "zero_based_atom_order_in_upstream_substrate_smiles",
          "selectivity_value": "",
          "selectivity_type": "regioselective_site_set",
          "selectivity_unit": "atom_index",
          "selectivity_sign_convention": "not_applicable",
          "stereochemistry_complete": "",
          "reported_yield_pct": "",
          "measurement_method": "literature-reported electrophilic aromatic substitution product",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "reagents": "",
          "reaction_class": "electrophilic aromatic substitution",
          "screen_id": "",
          "reference": "WO2015069310A1",
          "citation": "Kromann et al., Chemical Science (2018)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/jensengroup/db-regioselectivity/blob/f734ce480c61608c636c5d4c0e9866f6bcbbb9a9/LICENSE",
          "provenance": "db-regioselectivity commit f734ce480c61608c636c5d4c0e9866f6bcbbb9a9",
          "duplicate_group": "site_set:f4bc9715e02be6f11279f887e8ca0382dee49231b814d38dc006e2efb433095a",
          "chemical_split_group": "substrate:bf3a6e744c00a4f42e2b59ab2ac44a08c2dbfa95741b914f9903e08971a87bc2",
          "conditions_json": "{}",
          "source_metadata_json": "{\"observed_sites_raw\":\"2\",\"reference\":\"WO2015069310A1\",\"reported_yield_and_electrophile_raw\":\"100% (NBS)\"}"
        },
        {
          "sample_id": "regiosqm_eas:comp2",
          "dataset": "regiosqm_eas",
          "source_record_id": "comp2",
          "source_index": "1",
          "raw_reaction_smiles": "",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "n1cccn1c1ncccn1",
          "canonical_substrate_smiles": "c1cnc(-n2cccn2)nc1",
          "reactants": "",
          "products": "",
          "candidate_site_indices": "1;2;3;7;8;9",
          "observed_site_indices": "2",
          "observed_site_count": "1",
          "site_index_basis": "zero_based_atom_order_in_upstream_substrate_smiles",
          "selectivity_value": "",
          "selectivity_type": "regioselective_site_set",
          "selectivity_unit": "atom_index",
          "selectivity_sign_convention": "not_applicable",
          "stereochemistry_complete": "",
          "reported_yield_pct": "",
          "measurement_method": "literature-reported electrophilic aromatic substitution product",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "reagents": "",
          "reaction_class": "electrophilic aromatic substitution",
          "screen_id": "",
          "reference": "WO2008156739A1",
          "citation": "Kromann et al., Chemical Science (2018)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/jensengroup/db-regioselectivity/blob/f734ce480c61608c636c5d4c0e9866f6bcbbb9a9/LICENSE",
          "provenance": "db-regioselectivity commit f734ce480c61608c636c5d4c0e9866f6bcbbb9a9",
          "duplicate_group": "site_set:9abb08c585e77f3d039978a9c65427683714c8596959fa2ee858475b89010b05",
          "chemical_split_group": "substrate:bf2b7c339c10622f4b18ddc3c1e7eeedadc5fadaaac7c1c5299db2e16eabf948",
          "conditions_json": "{}",
          "source_metadata_json": "{\"observed_sites_raw\":\"2\",\"reference\":\"WO2008156739A1\",\"reported_yield_and_electrophile_raw\":\"85% (*Br2*)\"}"
        },
        {
          "sample_id": "regiosqm_eas:comp3",
          "dataset": "regiosqm_eas",
          "source_record_id": "comp3",
          "source_index": "2",
          "raw_reaction_smiles": "",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "n1ccc(n1c1c(cccc1)C)N",
          "canonical_substrate_smiles": "Cc1ccccc1-n1nccc1N",
          "reactants": "",
          "products": "",
          "candidate_site_indices": "1;2;7;8;9;10",
          "observed_site_indices": "2",
          "observed_site_count": "1",
          "site_index_basis": "zero_based_atom_order_in_upstream_substrate_smiles",
          "selectivity_value": "",
          "selectivity_type": "regioselective_site_set",
          "selectivity_unit": "atom_index",
          "selectivity_sign_convention": "not_applicable",
          "stereochemistry_complete": "",
          "reported_yield_pct": "",
          "measurement_method": "literature-reported electrophilic aromatic substitution product",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "reagents": "",
          "reaction_class": "electrophilic aromatic substitution",
          "screen_id": "",
          "reference": "US20100099681",
          "citation": "Kromann et al., Chemical Science (2018)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/jensengroup/db-regioselectivity/blob/f734ce480c61608c636c5d4c0e9866f6bcbbb9a9/LICENSE",
          "provenance": "db-regioselectivity commit f734ce480c61608c636c5d4c0e9866f6bcbbb9a9",
          "duplicate_group": "site_set:945edab145eab7a12b7b035cf50b2c9d9536caecaa61782c6f6d8d0fdd15e167",
          "chemical_split_group": "substrate:ee879aff1591c20832a02898abeb665be626f34ccd897f2a38061b283bf063a0",
          "conditions_json": "{}",
          "source_metadata_json": "{\"observed_sites_raw\":\"2\",\"reference\":\"US20100099681\",\"reported_yield_and_electrophile_raw\":\"82% (*Br2*)\"}"
        },
        {
          "sample_id": "regiosqm_eas:comp4",
          "dataset": "regiosqm_eas",
          "source_record_id": "comp4",
          "source_index": "3",
          "raw_reaction_smiles": "",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "n1c(cc(n1c1nnc(cc1)Cl)C)C",
          "canonical_substrate_smiles": "Cc1cc(C)n(-c2ccc(Cl)nn2)n1",
          "reactants": "",
          "products": "",
          "candidate_site_indices": "2;9;10",
          "observed_site_indices": "2",
          "observed_site_count": "1",
          "site_index_basis": "zero_based_atom_order_in_upstream_substrate_smiles",
          "selectivity_value": "",
          "selectivity_type": "regioselective_site_set",
          "selectivity_unit": "atom_index",
          "selectivity_sign_convention": "not_applicable",
          "stereochemistry_complete": "",
          "reported_yield_pct": "",
          "measurement_method": "literature-reported electrophilic aromatic substitution product",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "reagents": "",
          "reaction_class": "electrophilic aromatic substitution",
          "screen_id": "",
          "reference": "10.1007/BF02977751",
          "citation": "Kromann et al., Chemical Science (2018)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/jensengroup/db-regioselectivity/blob/f734ce480c61608c636c5d4c0e9866f6bcbbb9a9/LICENSE",
          "provenance": "db-regioselectivity commit f734ce480c61608c636c5d4c0e9866f6bcbbb9a9",
          "duplicate_group": "site_set:897d5ca0a00a274ac2c2ef9452469a9841531f841469775bcb5f17a8a05740b1",
          "chemical_split_group": "substrate:313b74df35e72ab5f76f82c49b61cfdcf13700a1e5f954f27c3c5de77b6269ae",
          "conditions_json": "{}",
          "source_metadata_json": "{\"observed_sites_raw\":\"2\",\"reference\":\"10.1007/BF02977751\",\"reported_yield_and_electrophile_raw\":\"74% (*SO2Cl2*)\"}"
        },
        {
          "sample_id": "regiosqm_eas:comp5",
          "dataset": "regiosqm_eas",
          "source_record_id": "comp5",
          "source_index": "4",
          "raw_reaction_smiles": "",
          "reaction_smiles": "",
          "canonical_reaction_smiles": "",
          "substrate_smiles": "c1cc(n[nH]1)c1ccc(c(c1)OC)[N+](=O)[O-]",
          "canonical_substrate_smiles": "COc1cc(-c2cc[nH]n2)ccc1[N+](=O)[O-]",
          "reactants": "",
          "products": "",
          "candidate_site_indices": "0;1;6;7;10",
          "observed_site_indices": "1",
          "observed_site_count": "1",
          "site_index_basis": "zero_based_atom_order_in_upstream_substrate_smiles",
          "selectivity_value": "",
          "selectivity_type": "regioselective_site_set",
          "selectivity_unit": "atom_index",
          "selectivity_sign_convention": "not_applicable",
          "stereochemistry_complete": "",
          "reported_yield_pct": "",
          "measurement_method": "literature-reported electrophilic aromatic substitution product",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "reagents": "",
          "reaction_class": "electrophilic aromatic substitution",
          "screen_id": "",
          "reference": "WO2007024843A3",
          "citation": "Kromann et al., Chemical Science (2018)",
          "license_spdx": "MIT",
          "license_url": "https://github.com/jensengroup/db-regioselectivity/blob/f734ce480c61608c636c5d4c0e9866f6bcbbb9a9/LICENSE",
          "provenance": "db-regioselectivity commit f734ce480c61608c636c5d4c0e9866f6bcbbb9a9",
          "duplicate_group": "site_set:1f062def28a03771f9620e4b2881d0c93387330803a3955ec7e6a5909cb0ddbe",
          "chemical_split_group": "substrate:6d8ef00ce2f1936e31dba14a72dd2a8fd35b29cbda662fbb76b129eb0c23e612",
          "conditions_json": "{}",
          "source_metadata_json": "{\"observed_sites_raw\":\"1\",\"reference\":\"WO2007024843A3\",\"reported_yield_and_electrophile_raw\":\"89% (NBS)\"}"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 535,
        "reaction_smiles": 535,
        "canonical_reaction_smiles": 535,
        "substrate_smiles": 0,
        "canonical_substrate_smiles": 0,
        "reactants": 535,
        "products": 535,
        "candidate_site_indices": 0,
        "observed_site_indices": 0,
        "observed_site_count": 0,
        "site_index_basis": 0,
        "selectivity_value": 535,
        "selectivity_type": 0,
        "selectivity_unit": 0,
        "selectivity_sign_convention": 0,
        "stereochemistry_complete": 535,
        "reported_yield_pct": 535,
        "measurement_method": 0,
        "temperature_c": 535,
        "time_hours": 535,
        "solvent": 535,
        "reagents": 535,
        "reaction_class": 0,
        "screen_id": 535,
        "reference": 69,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "conditions_json": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "observed_site_indices": {
          "kind": "categorical",
          "count": 535,
          "unique": 58,
          "top": [
            {
              "value": "2",
              "count": 79
            },
            {
              "value": "6",
              "count": 65
            },
            {
              "value": "0",
              "count": 63
            },
            {
              "value": "1",
              "count": 49
            },
            {
              "value": "8",
              "count": 42
            },
            {
              "value": "5",
              "count": 30
            },
            {
              "value": "7",
              "count": 21
            },
            {
              "value": "4",
              "count": 20
            }
          ]
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": null,
      "depiction": null
    },
    {
      "id": "synthesis/da",
      "task": "synthesis",
      "name": "da",
      "title": "Diels–Alder synthesis",
      "description": "Class-specific Diels–Alder synthesis benchmark.",
      "benchmark_role": "Evaluate synthesis prediction for Diels–Alder reactions.",
      "license": "Redistribution rights unresolved",
      "license_spdx": "LicenseRef-Unknown",
      "redistribution_partition": "excluded",
      "citations": [
        "lam2024every"
      ],
      "targets": [
        "reaction",
        "rsmi"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 11011,
      "size": 2340912,
      "sha256": "ddfb98a997ef53161ee43743dbd7431a31c5c674c172f5034e637eaad562afe0",
      "columns": [
        "code",
        "reaction_original",
        "reaction",
        "r_id",
        "rsmi"
      ],
      "sample": [],
      "split_counts": {},
      "null_counts": {},
      "target_summaries": {},
      "reaction_column": null,
      "reaction_text": null,
      "depiction": null
    },
    {
      "id": "synthesis/uspto_500",
      "task": "synthesis",
      "name": "uspto_500",
      "title": "USPTO-500 reagent prediction",
      "description": "Reagent and catalyst inference benchmark.",
      "benchmark_role": "Predict reagents and catalysts from patent reactions.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "lu2022unified"
      ],
      "targets": [
        "reagent"
      ],
      "split_values": [
        "train",
        "val",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 143535,
      "size": 4485501,
      "sha256": "fad362c125f8fc6195d49748bbd9f381ca4c9d3f03935d82f457b350ab46bef1",
      "columns": [
        "r_id",
        "rxn",
        "reagent",
        "split"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rxn": {
          "role": "reaction",
          "description": "Reaction SMILES string.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reagent": {
          "role": "target",
          "description": "Reagent or catalyst target.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "uspto_500_1",
          "rxn": "CCOC(=O)c1oc2cc(O)c(CC)cc2c(=O)c1-c1ccc(F)cc1.CI\u003e\u003eCCOC(=O)c1oc2cc(OC)c(CC)cc2c(=O)c1-c1ccc(F)cc1",
          "reagent": "CC(C)=O.O=C([O-])[O-].[K+].[K+]",
          "split": "val"
        },
        {
          "r_id": "uspto_500_2",
          "rxn": "COC(=O)c1cc(COc2ccc(-c3ccccc3OC)cc2)c(C)o1\u003e\u003eCOc1ccccc1-c1ccc(OCc2cc(C(=O)O)oc2C)cc1",
          "reagent": "C1CCOC1",
          "split": "val"
        },
        {
          "r_id": "uspto_500_3",
          "rxn": "CCOCc1c(C(=O)OCC)cnn1C(C)(C)C\u003e\u003eCCOCc1c(C(=O)O)cnn1C(C)(C)C",
          "reagent": "CO.O.O.[Li+].[Na+].[OH-].[OH-]",
          "split": "val"
        },
        {
          "r_id": "uspto_500_4",
          "rxn": "O=C1NCCC2CN(Cc3ccccc3)CC12\u003e\u003ec1ccc(CN2CC3CCNCC3C2)cc1",
          "reagent": "C1CCOC1.[Al+3].[H-].[H-].[H-].[H-].[Li+]",
          "split": "val"
        },
        {
          "r_id": "uspto_500_5",
          "rxn": "C1COCCN1.CCOc1ccc(-c2cc3c(ncn3CCBr)c(C#N)n2)cc1C(F)(F)F\u003e\u003eCCOc1ccc(-c2cc3c(ncn3CCN3CCOCC3)c(C#N)n2)cc1C(F)(F)F",
          "reagent": "CN(C)C=O.CO",
          "split": "val"
        }
      ],
      "split_counts": {
        "test": 14238,
        "train": 116360,
        "val": 12937
      },
      "null_counts": {
        "r_id": 0,
        "rxn": 0,
        "reagent": 0,
        "split": 0
      },
      "target_summaries": {
        "reagent": {
          "kind": "categorical",
          "count": 143535,
          "unique": 27759,
          "top": [
            {
              "value": "ClCCl.O=C(O)C(F)(F)F",
              "count": 2594
            },
            {
              "value": "CCN(CC)CC.ClCCl",
              "count": 2121
            },
            {
              "value": "ClCCl",
              "count": 1610
            },
            {
              "value": "CO.[Na+].[OH-]",
              "count": 1365
            },
            {
              "value": "Cl",
              "count": 1294
            },
            {
              "value": "CO.[Pd]",
              "count": 1231
            },
            {
              "value": "CN(C)C=O.O=C([O-])[O-].[K+].[K+]",
              "count": 1208
            },
            {
              "value": "C1CCOC1",
              "count": 1046
            }
          ]
        }
      },
      "reaction_column": "rxn",
      "reaction_text": "CCOC(=O)c1oc2cc(O)c(CC)cc2c(=O)c1-c1ccc(F)cc1.CI\u003e\u003eCCOC(=O)c1oc2cc(OC)c(CC)cc2c(=O)c1-c1ccc(F)cc1",
      "depiction": "_static/catalog-reactions/synthesis-uspto_500.svg"
    },
    {
      "id": "synthesis/uspto_50k",
      "task": "synthesis",
      "name": "uspto_50k",
      "title": "USPTO-50K synthesis",
      "description": "USPTO-50K synthesis and retrosynthesis benchmark.",
      "benchmark_role": "Evaluate single-step synthesis and retrosynthesis methods.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "chen2024precise",
        "liu2017retrosynthetic"
      ],
      "targets": [],
      "split_values": [
        "train",
        "valid",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 50016,
      "size": 4411638,
      "sha256": "a23d355405f037cc4ecc751cf094003f3b64c115dd212f20d99015bc9ba05ac4",
      "columns": [
        "r_id",
        "aam",
        "split",
        "source"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source": {
          "role": "provenance",
          "description": "Upstream source or subset marker.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "uspto_50k_1",
          "aam": "[cH:1]1[cH:9][cH:21][cH:10][cH:2][c:36]1[CH2:35][O:15][C:23](=[O:13])[NH:16][CH2:34][CH2:4][CH2:6][CH2:17][CH:26]([NH:7][C:8](=[O:5])[NH:25][c:14]1[c:27]([OH:12])[c:29]([C:3]([CH3:18])([CH3:19])[CH3:20])[cH:32][c:37]([O:28][CH3:33])[cH:30]1)[C:24](=[O:22])[O:31][CH3:11]\u003e\u003e[C:3]([CH3:18])([CH3:19])([CH3:20])[c:29]1[c:27…",
          "split": "train",
          "source": "US05849732"
        },
        {
          "r_id": "uspto_50k_2",
          "aam": "[cH:1]1[cH:14][c:10]2[c:23]([cH:11][n:25]1)[cH:17][cH:12][cH:4][c:31]2[NH2:28].[cH:2]1[c:20]([C:22]([OH:7])=[O:21])[s:18][c:24]([S:6][c:29]2[c:15]([Cl:26])[cH:8][n:19][cH:9][c:16]2[Cl:27])[c:30]1[N+:5]([O-:3])=[O:13]\u003e\u003e[cH:1]1[cH:14][c:10]2[c:23]([cH:11][n:25]1)[cH:17][cH:12][cH:4][c:31]2[NH:28][C:22]([c:20]1[cH:2][c:3…",
          "split": "train",
          "source": "US20120114765A1"
        },
        {
          "r_id": "uspto_50k_3",
          "aam": "[CH3:2][CH2:45][NH:40][CH2:46][CH3:3].[s:1]1[c:23](-[c:20]2[cH:28][cH:41][c:44]([CH:11]=[O:8])[cH:42][cH:29]2)[n:9][c:4]([CH3:33])[c:47]1[CH2:19][O:48][c:24]1[cH:17][cH:38][c:27]([CH:37]([c:34]2[cH:6][cH:31][o:35][n:49]2)[CH2:43][C:15]([N:5]2[C:10](=[O:16])[O:14][CH2:36][CH:25]2[CH2:30][c:7]2[cH:21][cH:12][cH:32][cH:1…",
          "split": "train",
          "source": "US08003648B2"
        },
        {
          "r_id": "uspto_50k_4",
          "aam": "[C:1]1([CH3:58])([CH3:59])[CH2:39][CH2:41][C:51]([CH2:23][N:50]2[CH2:17][CH2:15][N:53]([c:62]3[cH:54][cH:37][c:33]([C:44](=[O:6])[NH:42][S:21]([c:35]4[cH:13][c:49]([N+:7]([O-:9])=[O:14])[c:3]([NH:40][CH2:28][CH:38]5[CH2:26][NH:22][CH2:27]5)[cH:43][cH:24]4)(=[O:60])=[O:61])[c:45]([O:4][c:5]4[cH:2][c:63]5[c:34]([nH:8][c…",
          "split": "train",
          "source": "US09045475B2"
        },
        {
          "r_id": "uspto_50k_5",
          "aam": "[CH3:1][CH2:8][O:31][c:16]1[cH:6][cH:11][c:34]([O:15][c:21]2[c:25]3[c:2]([n:18]([CH:28]4[CH2:29][CH2:19][NH:26][CH2:20][CH2:30]4)[n:12][cH:7]3)[n:33][cH:4][n:27]2)[c:32]([F:9])[cH:35]1.[O:3]=[C:22]([Cl:5])[O:10][CH:17]1[CH2:13][CH2:23][CH2:24][CH2:14]1\u003e\u003e[CH3:1][CH2:8][O:31][c:16]1[cH:6][cH:11][c:34]([O:15][c:21]2[c:25…",
          "split": "train",
          "source": "US08188098B2"
        }
      ],
      "split_counts": {
        "test": 5007,
        "train": 40008,
        "valid": 5001
      },
      "null_counts": {
        "r_id": 0,
        "aam": 0,
        "split": 0,
        "source": 0
      },
      "target_summaries": {},
      "reaction_column": "aam",
      "reaction_text": "[cH:1]1[cH:9][cH:21][cH:10][cH:2][c:36]1[CH2:35][O:15][C:23](=[O:13])[NH:16][CH2:34][CH2:4][CH2:6][CH2:17][CH:26]([NH:7][C:8](=[O:5])[NH:25][c:14]1[c:27]([OH:12])[c:29]([C:3]([CH3:18])([CH3:19])[CH3:20])[cH:32][c:37]([O:28][CH3:33])[cH:30]1)[C:24](=[O:22])[O:31][CH3:11]\u003e\u003e[C:3]([CH3:18])([CH3:19])([CH3:20])[c:29]1[c:27]([OH:12])[c:14]([NH:25][C:8](=[O:5])[NH:7][CH:26]([CH2:17][CH2:6][CH2:4][CH2:34][NH2:16])[C:24](=[O:22])[O:31][CH3:11])[cH:30][c:37]([O:28][CH3:33])[cH:32]1",
      "depiction": "_static/catalog-reactions/synthesis-uspto_50k.svg"
    },
    {
      "id": "synthesis/uspto_mit",
      "task": "synthesis",
      "name": "uspto_mit",
      "title": "USPTO-MIT synthesis",
      "description": "Large-scale USPTO-MIT synthesis-prediction benchmark.",
      "benchmark_role": "Evaluate synthesis and reaction-center prediction at scale.",
      "license": "CC BY 4.0",
      "license_spdx": "CC-BY-4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "redistribution_partition": "main",
      "citations": [
        "jin2017predicting_outcomes"
      ],
      "targets": [
        "rc"
      ],
      "split_values": [
        "train",
        "valid",
        "test"
      ],
      "row_identifier": "r_id",
      "row_identifier_unique": true,
      "rows": 479035,
      "size": 57264696,
      "sha256": "74dffc5bb8e5fdfb41c11676deb5fedb9bb63d28325bdfc719ea68d8b8d9f33b",
      "columns": [
        "r_id",
        "aam",
        "split",
        "rc"
      ],
      "column_metadata": {
        "r_id": {
          "role": "identifier",
          "description": "Stable row identifier supplied by SynRXN.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "aam": {
          "role": "reaction",
          "description": "Atom-mapped reaction SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "split": {
          "role": "partition",
          "description": "Upstream training, validation, or test assignment.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "rc": {
          "role": "target",
          "description": "Reaction-center annotation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "r_id": "uspto_mit_1",
          "aam": "[C:1]([c:3]1[cH:19][n:9][c:14]([OH:5])[cH:4][cH:21]1)(=[O:20])[N:22]([CH3:8])[O:15][CH3:7].[CH:2]([CH2:6][Mg+:10])([CH3:11])[CH3:12].[Cl-:16].[O:13]1[CH2:23][CH2:18][CH2:17][CH2:24]1\u003e\u003e[C:1]([c:3]1[cH:19][n:9][c:14]([OH:5])[cH:4][cH:21]1)([CH2:6][CH:2]([CH3:11])[CH3:12])=[O:20]",
          "split": "train",
          "rc": "[(15, 19), (6, 15), (6, 8)]"
        },
        {
          "r_id": "uspto_mit_2",
          "aam": "[NH2:3][CH3:10].[O-:1][N+:11](=[O:6])[c:15]1[cH:4][c:9]([C:13](=[O:5])[OH:7])[cH:2][cH:16][c:14]1[Cl:12].[OH2:8]\u003e\u003e[O-:1][N+:11](=[O:6])[c:15]1[cH:4][c:9]([C:13](=[O:5])[OH:7])[cH:2][cH:16][c:14]1[NH:3][CH3:10]",
          "split": "train",
          "rc": "[(12, 13), (12, 15)]"
        },
        {
          "r_id": "uspto_mit_3",
          "aam": "[OH:5][CH:12]=[O:26].[cH:1]1[c:16]([NH2:14])[cH:2][cH:22][c:18](-[c:19]2[cH:9][c:15]3[n:3]([CH2:27][CH3:25])[cH:17][c:11]([C:6]([OH:8])=[O:13])[c:10](=[O:7])[c:4]3[cH:23][c:20]2[F:24])[cH:21]1\u003e\u003e[cH:1]1[c:16]([NH:14][CH:12]=[O:26])[cH:2][cH:22][c:18](-[c:19]2[cH:9][c:15]3[n:3]([CH2:27][CH3:25])[cH:17][c:11]([C:6]([OH:8…",
          "split": "train",
          "rc": "[(19, 25), (25, 27)]"
        },
        {
          "r_id": "uspto_mit_4",
          "aam": "[CH2:8]([Cl:14])[Cl:15].[N:1]([C:9]([Cl:22])=[C:51]([CH3:47])[CH3:48])([CH3:17])[CH3:18].[c:11]1([NH2:46])[n:20][cH:21][c:25]([CH3:41])[n:29][cH:27]1.[c:2]1([C:26]([N:31]2[CH2:3][CH2:13][CH2:4]2)=[O:45])[cH:7][n:40][c:43]([O:16][c:35]2[cH:6][c:23]([O:34][CH:28]([CH2:10][O:24][CH3:44])[CH3:53])[cH:36][c:30]([C:39](=[O:…",
          "split": "train",
          "rc": "[(25, 26), (25, 37), (25, 27)]"
        },
        {
          "r_id": "uspto_mit_5",
          "aam": "[Cl:2][c:27]1[c:19]2[c:18]([s:4][c:16]([Cl:9])[cH:23]2)[n:25][c:17](-[c:12]2[cH:5][cH:21][n:15][cH:22][cH:6]2)[n:20]1.[cH:1]1[c:7]([Cl:8])[c:11]([Cl:3])[cH:14][c:26]([CH2:10][NH2:13])[cH:24]1\u003e\u003e[cH:1]1[c:7]([Cl:8])[c:11]([Cl:3])[cH:14][c:26]([CH2:10][NH:13][c:27]2[c:19]3[c:18]([s:4][c:16]([Cl:9])[cH:23]3)[n:25][c:17](-…",
          "split": "train",
          "rc": "[(6, 12), (11, 12)]"
        }
      ],
      "split_counts": {
        "test": 40000,
        "train": 409035,
        "valid": 30000
      },
      "null_counts": {
        "r_id": 0,
        "aam": 3,
        "split": 0,
        "rc": 0
      },
      "target_summaries": {
        "rc": {
          "kind": "categorical",
          "count": 479035,
          "unique": 82888,
          "top": [
            {
              "value": "[(1, 2)]",
              "count": 4949
            },
            {
              "value": "[(1, 8)]",
              "count": 2872
            },
            {
              "value": "[(3, 8)]",
              "count": 2609
            },
            {
              "value": "[(1, 2), (1, 3)]",
              "count": 2543
            },
            {
              "value": "[(11, 12)]",
              "count": 1949
            },
            {
              "value": "[(14, 15)]",
              "count": 1886
            },
            {
              "value": "[(15, 16)]",
              "count": 1877
            },
            {
              "value": "[(13, 14)]",
              "count": 1812
            }
          ]
        }
      },
      "reaction_column": "aam",
      "reaction_text": "[C:1]([c:3]1[cH:19][n:9][c:14]([OH:5])[cH:4][cH:21]1)(=[O:20])[N:22]([CH3:8])[O:15][CH3:7].[CH:2]([CH2:6][Mg+:10])([CH3:11])[CH3:12].[Cl-:16].[O:13]1[CH2:23][CH2:18][CH2:17][CH2:24]1\u003e\u003e[C:1]([c:3]1[cH:19][n:9][c:14]([OH:5])[cH:4][cH:21]1)([CH2:6][CH:2]([CH3:11])[CH3:12])=[O:20]",
      "depiction": "_static/catalog-reactions/synthesis-uspto_mit.svg"
    },
    {
      "id": "yield/buchwald_hartwig_ood",
      "task": "yield",
      "name": "buchwald_hartwig_ood",
      "title": "Buchwald-Hartwig OOD yield benchmark",
      "description": "Curated multi-campaign Buchwald-Hartwig amination records normalized from the BH-HTE-OOD source, with out-of-range yields quarantined.",
      "benchmark_role": "Evaluate continuous yield prediction and out-of-distribution generalization across substrates, catalysts, conditions, and contributing campaigns.",
      "license": "Apache-2.0",
      "license_spdx": "Apache-2.0",
      "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
      "redistribution_partition": "main",
      "citations": [
        "neves2026bh"
      ],
      "targets": [
        "yield_pct"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 27438,
      "size": 3109259,
      "sha256": "1cae5ff9010813e242f6de2dc6bd3e33342f759be79c5d88ac4f3f46dc4ec409",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "reactants",
        "reagents",
        "products",
        "yield_pct",
        "yield_measurement_type",
        "measurement_method",
        "temperature_c",
        "time_hours",
        "solvent",
        "catalyst",
        "base",
        "selectivity",
        "mass_ion_count",
        "reaction_class",
        "screen_id",
        "notebook_id",
        "upstream_split",
        "source",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "conditions_json",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_pct": {
          "role": "target",
          "description": "Reported reaction yield on a validated 0 to 100 percent scale.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_measurement_type": {
          "role": "provenance",
          "description": "Upstream yield type or normalized measurement category.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "measurement_method": {
          "role": "provenance",
          "description": "Experimental or analytical method used to determine the yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent": {
          "role": "feature",
          "description": "Solvent or solvent mixture reported for the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "catalyst": {
          "role": "feature",
          "description": "Catalyst or catalyst system reported for the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "base": {
          "role": "feature",
          "description": "Base reported for the reaction.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity": {
          "role": "target",
          "description": "Numeric product-selectivity measurement when the upstream value is quantitative.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "mass_ion_count": {
          "role": "feature",
          "description": "HiTEA mass-ion count retained from the upstream analytical record.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_class": {
          "role": "provenance",
          "description": "Upstream reaction class or campaign label.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "screen_id": {
          "role": "provenance",
          "description": "Identifier of the upstream high-throughput experiment screen.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "notebook_id": {
          "role": "provenance",
          "description": "Identifier of the upstream experiment notebook.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "source": {
          "role": "provenance",
          "description": "Upstream source or subset marker.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "bh_hte_ood:00000_d1bca8bd2e72",
          "dataset": "buchwald_hartwig_ood",
          "source_record_id": "0",
          "source_index": "0",
          "raw_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1.CS(=O)(=O)O[Pd]1(\u003c-Nc2ccccc2-c2ccccc21)\u003c-P(c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.C1CCC2=NCCCN2CC1.CS(C)=O\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.C1CCC2=NCCCN2CC1.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "canonical_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reactants": "Brc1cccnc1.CC(N)CCc1ccccc1",
          "reagents": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.C1CCC2=NCCCN2CC1.CS(C)=O",
          "products": "CC(CCc1ccccc1)Nc1cccnc1",
          "yield_pct": "0",
          "yield_measurement_type": "hte_cad_or_isolated_harmonized",
          "measurement_method": "CAD or isolated yield; harmonized upstream",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "CS(C)=O",
          "catalyst": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12",
          "base": "C1CCC2=NCCCN2CC1",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "Buchwald-Hartwig C-N coupling",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "",
          "source": "Dreher 2014",
          "citation": "10.1038/s43588-026-01017-6",
          "license_spdx": "Apache-2.0",
          "license_url": "https://github.com/schwallergroup/bh-hte-ood/blob/a2770413fce269b49a35fb4b2e6471f25632d2ef/LICENSE.txt",
          "provenance": "Neves et al. Nat Comput Sci 2026; bh-hte-ood curation",
          "duplicate_group": "experiment:475de5940e294c19e5a75b0acfcdeb828b98742953f12870f8d82f8743b13c3d",
          "chemical_split_group": "reaction:e4c77a9c9841a070e80ecfb92f9013831ca122b9a37d761e5b5dfc650e706d32",
          "conditions_json": "{\"base\":\"C1CCC2=NCCCN2CC1\",\"base_name\":\"DBU\",\"catalyst\":\"CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12\",\"catalyst_name\":\"binap-pd-g3\",\"solvent\":\"CS(C)=O\",\"solvent_name\":\"DMSO\"}",
          "source_metadata_json": "{\"upstream_labels\":\"0\"}"
        },
        {
          "sample_id": "bh_hte_ood:00001_1d9cefec9f7b",
          "dataset": "buchwald_hartwig_ood",
          "source_record_id": "1",
          "source_index": "1",
          "raw_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1.CS(=O)(=O)O[Pd]1(\u003c-Nc2ccccc2-c2ccccc21)\u003c-P(c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN1CCCN2CCCN=C12.CS(C)=O\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN1CCCN2CCCN=C12.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "canonical_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reactants": "Brc1cccnc1.CC(N)CCc1ccccc1",
          "reagents": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN1CCCN2CCCN=C12.CS(C)=O",
          "products": "CC(CCc1ccccc1)Nc1cccnc1",
          "yield_pct": "0",
          "yield_measurement_type": "hte_cad_or_isolated_harmonized",
          "measurement_method": "CAD or isolated yield; harmonized upstream",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "CS(C)=O",
          "catalyst": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12",
          "base": "CN1CCCN2CCCN=C12",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "Buchwald-Hartwig C-N coupling",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "",
          "source": "Dreher 2014",
          "citation": "10.1038/s43588-026-01017-6",
          "license_spdx": "Apache-2.0",
          "license_url": "https://github.com/schwallergroup/bh-hte-ood/blob/a2770413fce269b49a35fb4b2e6471f25632d2ef/LICENSE.txt",
          "provenance": "Neves et al. Nat Comput Sci 2026; bh-hte-ood curation",
          "duplicate_group": "experiment:31c02cf213906984e971210fac5a310396e99d4b24592159131823fe75b800d8",
          "chemical_split_group": "reaction:e4c77a9c9841a070e80ecfb92f9013831ca122b9a37d761e5b5dfc650e706d32",
          "conditions_json": "{\"base\":\"CN1CCCN2CCCN=C12\",\"base_name\":\"MTBD\",\"catalyst\":\"CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12\",\"catalyst_name\":\"binap-pd-g3\",\"solvent\":\"CS(C)=O\",\"solvent_name\":\"DMSO\"}",
          "source_metadata_json": "{\"upstream_labels\":\"0\"}"
        },
        {
          "sample_id": "bh_hte_ood:00002_de35c981916d",
          "dataset": "buchwald_hartwig_ood",
          "source_record_id": "2",
          "source_index": "2",
          "raw_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1.CS(=O)(=O)O[Pd]1(\u003c-Nc2ccccc2-c2ccccc21)\u003c-P(c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN(C)C(=NC(C)(C)C)N(C)C.CS(C)=O\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN(C)C(=NC(C)(C)C)N(C)C.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "canonical_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reactants": "Brc1cccnc1.CC(N)CCc1ccccc1",
          "reagents": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CN(C)C(=NC(C)(C)C)N(C)C.CS(C)=O",
          "products": "CC(CCc1ccccc1)Nc1cccnc1",
          "yield_pct": "0",
          "yield_measurement_type": "hte_cad_or_isolated_harmonized",
          "measurement_method": "CAD or isolated yield; harmonized upstream",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "CS(C)=O",
          "catalyst": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12",
          "base": "CN(C)C(=NC(C)(C)C)N(C)C",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "Buchwald-Hartwig C-N coupling",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "",
          "source": "Dreher 2014",
          "citation": "10.1038/s43588-026-01017-6",
          "license_spdx": "Apache-2.0",
          "license_url": "https://github.com/schwallergroup/bh-hte-ood/blob/a2770413fce269b49a35fb4b2e6471f25632d2ef/LICENSE.txt",
          "provenance": "Neves et al. Nat Comput Sci 2026; bh-hte-ood curation",
          "duplicate_group": "experiment:59d3b7f3f235f4640b35c31685fa6856983174faf064b477ac76f5c2071164ce",
          "chemical_split_group": "reaction:e4c77a9c9841a070e80ecfb92f9013831ca122b9a37d761e5b5dfc650e706d32",
          "conditions_json": "{\"base\":\"CN(C)C(=NC(C)(C)C)N(C)C\",\"base_name\":\"BTMG\",\"catalyst\":\"CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12\",\"catalyst_name\":\"binap-pd-g3\",\"solvent\":\"CS(C)=O\",\"solvent_name\":\"DMSO\"}",
          "source_metadata_json": "{\"upstream_labels\":\"0\"}"
        },
        {
          "sample_id": "bh_hte_ood:00003_29345e50df37",
          "dataset": "buchwald_hartwig_ood",
          "source_record_id": "3",
          "source_index": "3",
          "raw_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1.CS(=O)(=O)O[Pd]1(\u003c-Nc2ccccc2-c2ccccc21)\u003c-P(c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CCN(CC)P1(=NC(C)(C)C)N(C)CCCN1C.CS(C)=O\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CCN(CC)P1(=NC(C)(C)C)N(C)CCCN1C.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "canonical_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reactants": "Brc1cccnc1.CC(N)CCc1ccccc1",
          "reagents": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CCN(CC)P1(=NC(C)(C)C)N(C)CCCN1C.CS(C)=O",
          "products": "CC(CCc1ccccc1)Nc1cccnc1",
          "yield_pct": "0.13729459",
          "yield_measurement_type": "hte_cad_or_isolated_harmonized",
          "measurement_method": "CAD or isolated yield; harmonized upstream",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "CS(C)=O",
          "catalyst": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12",
          "base": "CCN(CC)P1(=NC(C)(C)C)N(C)CCCN1C",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "Buchwald-Hartwig C-N coupling",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "",
          "source": "Dreher 2014",
          "citation": "10.1038/s43588-026-01017-6",
          "license_spdx": "Apache-2.0",
          "license_url": "https://github.com/schwallergroup/bh-hte-ood/blob/a2770413fce269b49a35fb4b2e6471f25632d2ef/LICENSE.txt",
          "provenance": "Neves et al. Nat Comput Sci 2026; bh-hte-ood curation",
          "duplicate_group": "experiment:9fedca7388a06d89b5e80a9ddb6f6b37f28e5b7d2144fb9c144f19f7b0c9bf57",
          "chemical_split_group": "reaction:e4c77a9c9841a070e80ecfb92f9013831ca122b9a37d761e5b5dfc650e706d32",
          "conditions_json": "{\"base\":\"CCN(CC)P1(=NC(C)(C)C)N(C)CCCN1C\",\"base_name\":\"BEMP\",\"catalyst\":\"CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12\",\"catalyst_name\":\"binap-pd-g3\",\"solvent\":\"CS(C)=O\",\"solvent_name\":\"DMSO\"}",
          "source_metadata_json": "{\"upstream_labels\":\"0\"}"
        },
        {
          "sample_id": "bh_hte_ood:00004_72320feb28c1",
          "dataset": "buchwald_hartwig_ood",
          "source_record_id": "4",
          "source_index": "4",
          "raw_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1.CS(=O)(=O)O[Pd]1(\u003c-Nc2ccccc2-c2ccccc21)\u003c-P(c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1.CS(C)=O\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "canonical_reaction_smiles": "Brc1cccnc1.CC(N)CCc1ccccc1\u003e\u003eCC(CCc1ccccc1)Nc1cccnc1",
          "reactants": "Brc1cccnc1.CC(N)CCc1ccccc1",
          "reagents": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1.CS(C)=O",
          "products": "CC(CCc1ccccc1)Nc1cccnc1",
          "yield_pct": "0",
          "yield_measurement_type": "hte_cad_or_isolated_harmonized",
          "measurement_method": "CAD or isolated yield; harmonized upstream",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "CS(C)=O",
          "catalyst": "CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12",
          "base": "CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "Buchwald-Hartwig C-N coupling",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "",
          "source": "Dreher 2014",
          "citation": "10.1038/s43588-026-01017-6",
          "license_spdx": "Apache-2.0",
          "license_url": "https://github.com/schwallergroup/bh-hte-ood/blob/a2770413fce269b49a35fb4b2e6471f25632d2ef/LICENSE.txt",
          "provenance": "Neves et al. Nat Comput Sci 2026; bh-hte-ood curation",
          "duplicate_group": "experiment:44aa541019e4923fab3fe69f0071c5b32ecb99cc2f5cfe696b3b54aea283fe58",
          "chemical_split_group": "reaction:e4c77a9c9841a070e80ecfb92f9013831ca122b9a37d761e5b5dfc650e706d32",
          "conditions_json": "{\"base\":\"CC(C)(C)N=P(N1CCCC1)(N1CCCC1)N1CCCC1\",\"base_name\":\"BTTP\",\"catalyst\":\"CS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12\",\"catalyst_name\":\"binap-pd-g3\",\"solvent\":\"CS(C)=O\",\"solvent_name\":\"DMSO\"}",
          "source_metadata_json": "{\"upstream_labels\":\"0\"}"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 0,
        "reaction_smiles": 0,
        "canonical_reaction_smiles": 0,
        "reactants": 0,
        "reagents": 0,
        "products": 0,
        "yield_pct": 0,
        "yield_measurement_type": 0,
        "measurement_method": 0,
        "temperature_c": 27438,
        "time_hours": 27438,
        "solvent": 0,
        "catalyst": 0,
        "base": 0,
        "selectivity": 27438,
        "mass_ion_count": 27438,
        "reaction_class": 0,
        "screen_id": 27438,
        "notebook_id": 27438,
        "upstream_split": 27438,
        "source": 0,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "conditions_json": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "yield_pct": {
          "kind": "numeric",
          "count": 27438,
          "min": 0.0,
          "max": 100.0,
          "mean": 20.37814088351345
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "Brc1cccnc1.CC(N)CCc1ccccc1\u003eCS(=O)(=O)[O][Pd]1(\u003c-[NH2]c2ccccc2-c2cccc[c]21)\u003c-[P](c1ccccc1)(c1ccccc1)c1ccc2ccccc2c1-c1c(P(c2ccccc2)c2ccccc2)ccc2ccccc12.C1CCC2=NCCCN2CC1.CS(C)=O\u003eCC(CCc1ccccc1)Nc1cccnc1",
      "depiction": "_static/catalog-reactions/yield-buchwald_hartwig_ood.svg"
    },
    {
      "id": "yield/hitea",
      "task": "yield",
      "name": "hitea",
      "title": "HiTEA reaction yield benchmark",
      "description": "High-throughput experimentation records from the public HiTEA chemical reactome table with atom maps removed and analytical metadata retained.",
      "benchmark_role": "Evaluate yield prediction on diverse high-throughput reaction classes with structured experimental context and abundant zero-yield observations.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "kingsmith2024reactome"
      ],
      "targets": [
        "yield_pct"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 39546,
      "size": 2929498,
      "sha256": "f0e0d0db9f37643bcebb5c9b6a29a9a6a950f7e92c05fc4541a07d9ca3d1d0e9",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "reactants",
        "reagents",
        "products",
        "yield_pct",
        "yield_measurement_type",
        "measurement_method",
        "temperature_c",
        "time_hours",
        "solvent",
        "catalyst",
        "base",
        "selectivity",
        "mass_ion_count",
        "reaction_class",
        "screen_id",
        "notebook_id",
        "upstream_split",
        "source",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "conditions_json",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_pct": {
          "role": "target",
          "description": "Reported reaction yield on a validated 0 to 100 percent scale.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_measurement_type": {
          "role": "provenance",
          "description": "Upstream yield type or normalized measurement category.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "measurement_method": {
          "role": "provenance",
          "description": "Experimental or analytical method used to determine the yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent": {
          "role": "feature",
          "description": "Solvent or solvent mixture reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "catalyst": {
          "role": "feature",
          "description": "Catalyst or catalyst system reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "base": {
          "role": "feature",
          "description": "Base reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity": {
          "role": "target",
          "description": "Numeric product-selectivity measurement when the upstream value is quantitative.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "mass_ion_count": {
          "role": "feature",
          "description": "HiTEA mass-ion count retained from the upstream analytical record.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_class": {
          "role": "provenance",
          "description": "Upstream reaction class or campaign label.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "screen_id": {
          "role": "provenance",
          "description": "Identifier of the upstream high-throughput experiment screen.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "notebook_id": {
          "role": "provenance",
          "description": "Identifier of the upstream experiment notebook.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "source": {
          "role": "provenance",
          "description": "Upstream source or subset marker.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "hitea:RKB-04072174",
          "dataset": "hitea",
          "source_record_id": "RKB-04072174",
          "source_index": "15408",
          "raw_reaction_smiles": "[F:1][c:2]1[c:11]([c:7]2[cH:6][c:4]([Br:5])[cH:3]1)[nH:10][n:9][cH:8]2.[CH3:12]OS(OC)(=O)=O\u003e\u003e[CH3:12][n:10]1[c:11]([c:7]2[cH:8][n:9]1)[c:2]([F:1])[cH:3][c:4]([Br:5])[cH:6]2",
          "reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "canonical_reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "reactants": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12",
          "reagents": "PMP",
          "products": "Cn1ncc2cc(Br)cc(F)c21",
          "yield_pct": "20",
          "yield_measurement_type": "uv_area_assay",
          "measurement_method": "Product_Yield_PCT_Area_UV",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "MeCN",
          "catalyst": "",
          "base": "",
          "selectivity": "18.21035672",
          "mass_ion_count": "547137.877",
          "reaction_class": "Alkylation",
          "screen_id": "SCRN_11",
          "notebook_id": "00119131-2953",
          "upstream_split": "",
          "source": "HiTEA",
          "citation": "HiTEA repository release",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv",
          "duplicate_group": "experiment:63e15420ef0a1f2e5cdee0ec8926c221b13d9cc3525a5659a9f8b3141373c31f",
          "chemical_split_group": "reaction:70a1f2b8258eda6ccfa7fbd6a4eac3e7c95a57547115b3c24aa1bcf2c48969a3",
          "conditions_json": "{\"reagent_1\":\"PMP\",\"solvent\":\"MeCN\",\"temperature_c\":\"25.0\",\"time_hours\":\"18.0\"}",
          "source_metadata_json": "{\"keyword\":\"ALKYLATION\",\"product_id\":\"PF-07225965\",\"reaction_group\":\"Lewis Acid Base Screening\",\"selectivity_raw\":\"18.21035672\",\"uv_wavelength_nm\":\"280.0\"}"
        },
        {
          "sample_id": "hitea:RKB-04072175",
          "dataset": "hitea",
          "source_record_id": "RKB-04072175",
          "source_index": "16887",
          "raw_reaction_smiles": "[F:1][c:2]1[c:11]([c:7]2[cH:6][c:4]([Br:5])[cH:3]1)[nH:10][n:9][cH:8]2.[CH3:12]OS(OC)(=O)=O\u003e\u003e[CH3:12][n:10]1[c:11]([c:7]2[cH:8][n:9]1)[c:2]([F:1])[cH:3][c:4]([Br:5])[cH:6]2",
          "reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "canonical_reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "reactants": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12",
          "reagents": "PS",
          "products": "Cn1ncc2cc(Br)cc(F)c21",
          "yield_pct": "19",
          "yield_measurement_type": "uv_area_assay",
          "measurement_method": "Product_Yield_PCT_Area_UV",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "MeCN",
          "catalyst": "",
          "base": "",
          "selectivity": "17.47569803",
          "mass_ion_count": "810670.4238",
          "reaction_class": "Alkylation",
          "screen_id": "SCRN_11",
          "notebook_id": "00119131-2953",
          "upstream_split": "",
          "source": "HiTEA",
          "citation": "HiTEA repository release",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv",
          "duplicate_group": "experiment:5c5436f5319e057137c6ef34e335de4241add569e3bb994682223eec1f50a6de",
          "chemical_split_group": "reaction:70a1f2b8258eda6ccfa7fbd6a4eac3e7c95a57547115b3c24aa1bcf2c48969a3",
          "conditions_json": "{\"reagent_1\":\"PS\",\"solvent\":\"MeCN\",\"temperature_c\":\"25.0\",\"time_hours\":\"18.0\"}",
          "source_metadata_json": "{\"keyword\":\"ALKYLATION\",\"product_id\":\"PF-07225965\",\"reaction_group\":\"Lewis Acid Base Screening\",\"selectivity_raw\":\"17.47569803\",\"uv_wavelength_nm\":\"280.0\"}"
        },
        {
          "sample_id": "hitea:RKB-04072176",
          "dataset": "hitea",
          "source_record_id": "RKB-04072176",
          "source_index": "16888",
          "raw_reaction_smiles": "[CH3:1]OS(OC)(=O)=O.[F:2][c:3]1[c:12]([c:8]2[cH:7][c:5]([Br:6])[cH:4]1)[nH:11][n:10][cH:9]2\u003e\u003e[CH3:1][n:11]1[c:12]([c:8]2[cH:9][n:10]1)[c:3]([F:2])[cH:4][c:5]([Br:6])[cH:7]2",
          "reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "canonical_reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "reactants": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12",
          "reagents": "K2CO3(aq.)",
          "products": "Cn1ncc2cc(Br)cc(F)c21",
          "yield_pct": "19",
          "yield_measurement_type": "uv_area_assay",
          "measurement_method": "Product_Yield_PCT_Area_UV",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "tAmOH",
          "catalyst": "",
          "base": "",
          "selectivity": "19.3656096",
          "mass_ion_count": "48737.92749",
          "reaction_class": "Alkylation",
          "screen_id": "SCRN_11",
          "notebook_id": "00119131-2953",
          "upstream_split": "",
          "source": "HiTEA",
          "citation": "HiTEA repository release",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv",
          "duplicate_group": "experiment:0dcb85b3121a4beedf3536b05eefafe0a111a8b470244c1da2d033b168a5c080",
          "chemical_split_group": "reaction:70a1f2b8258eda6ccfa7fbd6a4eac3e7c95a57547115b3c24aa1bcf2c48969a3",
          "conditions_json": "{\"reagent_1\":\"K2CO3(aq.)\",\"solvent\":\"tAmOH\",\"temperature_c\":\"25.0\",\"time_hours\":\"18.0\"}",
          "source_metadata_json": "{\"keyword\":\"ALKYLATION\",\"product_id\":\"PF-07225965\",\"reaction_group\":\"Lewis Acid Base Screening\",\"selectivity_raw\":\"19.3656096\",\"uv_wavelength_nm\":\"280.0\"}"
        },
        {
          "sample_id": "hitea:RKB-04072177",
          "dataset": "hitea",
          "source_record_id": "RKB-04072177",
          "source_index": "16889",
          "raw_reaction_smiles": "[F:1][c:2]1[c:11]([c:7]2[cH:6][c:4]([Br:5])[cH:3]1)[nH:10][n:9][cH:8]2.[CH3:12]OS(OC)(=O)=O\u003e\u003e[CH3:12][n:10]1[c:11]([c:7]2[cH:8][n:9]1)[c:2]([F:1])[cH:3][c:4]([Br:5])[cH:6]2",
          "reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "canonical_reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "reactants": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12",
          "reagents": "CsOPiv",
          "products": "Cn1ncc2cc(Br)cc(F)c21",
          "yield_pct": "19",
          "yield_measurement_type": "uv_area_assay",
          "measurement_method": "Product_Yield_PCT_Area_UV",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "MeCN",
          "catalyst": "",
          "base": "",
          "selectivity": "9.895099927",
          "mass_ion_count": "596770.291",
          "reaction_class": "Alkylation",
          "screen_id": "SCRN_11",
          "notebook_id": "00119131-2953",
          "upstream_split": "",
          "source": "HiTEA",
          "citation": "HiTEA repository release",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv",
          "duplicate_group": "experiment:6625aa24c3f831341e78b64740ce0def53ac0d128547b907f5cbf2b9d9d51f97",
          "chemical_split_group": "reaction:70a1f2b8258eda6ccfa7fbd6a4eac3e7c95a57547115b3c24aa1bcf2c48969a3",
          "conditions_json": "{\"reagent_1\":\"CsOPiv\",\"solvent\":\"MeCN\",\"temperature_c\":\"25.0\",\"time_hours\":\"18.0\"}",
          "source_metadata_json": "{\"keyword\":\"ALKYLATION\",\"product_id\":\"PF-07225965\",\"reaction_group\":\"Lewis Acid Base Screening\",\"selectivity_raw\":\"9.895099927\",\"uv_wavelength_nm\":\"280.0\"}"
        },
        {
          "sample_id": "hitea:RKB-04072178",
          "dataset": "hitea",
          "source_record_id": "RKB-04072178",
          "source_index": "17100",
          "raw_reaction_smiles": "[F:1][c:2]1[c:11]([c:7]2[cH:6][c:4]([Br:5])[cH:3]1)[nH:10][n:9][cH:8]2.[CH3:12]OS(OC)(=O)=O\u003e\u003e[CH3:12][n:10]1[c:11]([c:7]2[cH:8][n:9]1)[c:2]([F:1])[cH:3][c:4]([Br:5])[cH:6]2",
          "reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "canonical_reaction_smiles": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
          "reactants": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12",
          "reagents": "Na3PO4",
          "products": "Cn1ncc2cc(Br)cc(F)c21",
          "yield_pct": "18",
          "yield_measurement_type": "uv_area_assay",
          "measurement_method": "Product_Yield_PCT_Area_UV",
          "temperature_c": "25",
          "time_hours": "18",
          "solvent": "Toluene",
          "catalyst": "",
          "base": "",
          "selectivity": "34.52513893",
          "mass_ion_count": "18128.25781",
          "reaction_class": "Alkylation",
          "screen_id": "SCRN_11",
          "notebook_id": "00119131-2953",
          "upstream_split": "",
          "source": "HiTEA",
          "citation": "HiTEA repository release",
          "license_spdx": "MIT",
          "license_url": "https://github.com/emmaking-smith/HiTEA/blob/ccc8cce274e70429498be829dd3bc57754f62265/LICENSE",
          "provenance": "HiTEA 8_SEPT_APPROVED_full_dataset.csv",
          "duplicate_group": "experiment:bc59b3f65eb2dff96ef7a9adf02887d217b7f6a3139287b12d98ef41cfcd5fd4",
          "chemical_split_group": "reaction:70a1f2b8258eda6ccfa7fbd6a4eac3e7c95a57547115b3c24aa1bcf2c48969a3",
          "conditions_json": "{\"reagent_1\":\"Na3PO4\",\"solvent\":\"Toluene\",\"temperature_c\":\"25.0\",\"time_hours\":\"18.0\"}",
          "source_metadata_json": "{\"keyword\":\"ALKYLATION\",\"product_id\":\"PF-07225965\",\"reaction_group\":\"Lewis Acid Base Screening\",\"selectivity_raw\":\"34.52513893\",\"uv_wavelength_nm\":\"280.0\"}"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 0,
        "reaction_smiles": 0,
        "canonical_reaction_smiles": 0,
        "reactants": 192,
        "reagents": 7439,
        "products": 0,
        "yield_pct": 0,
        "yield_measurement_type": 0,
        "measurement_method": 0,
        "temperature_c": 711,
        "time_hours": 1738,
        "solvent": 326,
        "catalyst": 24618,
        "base": 39546,
        "selectivity": 28154,
        "mass_ion_count": 219,
        "reaction_class": 0,
        "screen_id": 0,
        "notebook_id": 0,
        "upstream_split": 39546,
        "source": 0,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "conditions_json": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "yield_pct": {
          "kind": "numeric",
          "count": 39546,
          "min": 0.0,
          "max": 100.0,
          "mean": 12.514894047438426
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "COS(=O)(=O)OC.Fc1cc(Br)cc2cn[nH]c12\u003e\u003eCn1ncc2cc(Br)cc(F)c21",
      "depiction": "_static/catalog-reactions/yield-hitea.svg"
    },
    {
      "id": "yield/uspto_yield",
      "task": "yield",
      "name": "uspto_yield",
      "title": "USPTO patent yield benchmark",
      "description": "Lowe USPTO patent reactions curated into numerical-yield train, validation, and test partitions by Schwaller and co-workers.",
      "benchmark_role": "Train and evaluate large-scale continuous yield prediction while retaining the published upstream partitions.",
      "license": "MIT",
      "license_spdx": "MIT",
      "license_url": "https://spdx.org/licenses/MIT.html",
      "redistribution_partition": "main",
      "citations": [
        "minidis2021uspto_yield",
        "lowe2017uspto"
      ],
      "targets": [
        "yield_pct"
      ],
      "row_identifier": "sample_id",
      "row_identifier_unique": true,
      "rows": 526468,
      "size": 114345878,
      "sha256": "a95706078ebba47315a91f853f27a3a3494e344b8ce782d53df0a5e5d5aa6f5b",
      "columns": [
        "sample_id",
        "dataset",
        "source_record_id",
        "source_index",
        "raw_reaction_smiles",
        "reaction_smiles",
        "canonical_reaction_smiles",
        "reactants",
        "reagents",
        "products",
        "yield_pct",
        "yield_measurement_type",
        "measurement_method",
        "temperature_c",
        "time_hours",
        "solvent",
        "catalyst",
        "base",
        "selectivity",
        "mass_ion_count",
        "reaction_class",
        "screen_id",
        "notebook_id",
        "upstream_split",
        "source",
        "citation",
        "license_spdx",
        "license_url",
        "provenance",
        "duplicate_group",
        "chemical_split_group",
        "conditions_json",
        "source_metadata_json"
      ],
      "column_metadata": {
        "sample_id": {
          "role": "identifier",
          "description": "Stable SynRXN identifier for a normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "dataset": {
          "role": "provenance",
          "description": "Normalized SynRXN dataset name.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_record_id": {
          "role": "source_identifier",
          "description": "Identifier retained from the upstream record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_index": {
          "role": "source_identifier",
          "description": "Zero-based position of the record in the upstream table.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "raw_reaction_smiles": {
          "role": "provenance",
          "description": "Reaction SMILES exactly as supplied by the upstream source.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_smiles": {
          "role": "reaction",
          "description": "Recorded or normalized reaction SMILES with reactants, optional middle-field agents, and products.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "canonical_reaction_smiles": {
          "role": "reaction",
          "description": "Canonicalized reaction SMILES used for chemical grouping when canonicalization succeeds.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reactants": {
          "role": "reaction",
          "description": "Reactant side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "reagents": {
          "role": "target",
          "description": "Order-invariant dot-separated set of molecules explicitly annotated or conservatively inferred as reagents.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "products": {
          "role": "reaction",
          "description": "Product side of the normalized reaction SMILES.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_pct": {
          "role": "target",
          "description": "Reported reaction yield on a validated 0 to 100 percent scale.",
          "logical_type": "number",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "yield_measurement_type": {
          "role": "provenance",
          "description": "Upstream yield type or normalized measurement category.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "measurement_method": {
          "role": "provenance",
          "description": "Experimental or analytical method used to determine the yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "temperature_c": {
          "role": "feature",
          "description": "Reaction temperature in degrees Celsius when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "time_hours": {
          "role": "feature",
          "description": "Reaction duration in hours when reported.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "solvent": {
          "role": "feature",
          "description": "Solvent or solvent mixture reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "catalyst": {
          "role": "feature",
          "description": "Catalyst or catalyst system reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "base": {
          "role": "feature",
          "description": "Base reported for the reaction.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "selectivity": {
          "role": "target",
          "description": "Numeric product-selectivity measurement when the upstream value is quantitative.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "mass_ion_count": {
          "role": "feature",
          "description": "HiTEA mass-ion count retained from the upstream analytical record.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "reaction_class": {
          "role": "provenance",
          "description": "Upstream reaction class or campaign label.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "screen_id": {
          "role": "provenance",
          "description": "Identifier of the upstream high-throughput experiment screen.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "notebook_id": {
          "role": "provenance",
          "description": "Identifier of the upstream experiment notebook.",
          "logical_type": "string",
          "nullable": true,
          "unit": null,
          "quantity_kind": null
        },
        "upstream_split": {
          "role": "partition",
          "description": "Published upstream partition label retained without treating it as a universal SynRXN split.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source": {
          "role": "provenance",
          "description": "Upstream source or subset marker.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "citation": {
          "role": "provenance",
          "description": "Upstream citation label embedded in the normalized record.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_spdx": {
          "role": "provenance",
          "description": "SPDX identifier for the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "license_url": {
          "role": "provenance",
          "description": "URL of the upstream dataset license.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "provenance": {
          "role": "provenance",
          "description": "Human-readable description of the pinned upstream source snapshot.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "duplicate_group": {
          "role": "partition",
          "description": "Stable hash grouping records with the same normalized experiment representation.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "chemical_split_group": {
          "role": "partition",
          "description": "Stable hash grouping records by normalized chemical transformation independently of yield.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "conditions_json": {
          "role": "context",
          "description": "Compact JSON preserving structured operating conditions beyond the normalized scalar columns.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        },
        "source_metadata_json": {
          "role": "provenance",
          "description": "JSON object preserving additional upstream fields and unnormalized values.",
          "logical_type": "string",
          "nullable": false,
          "unit": null,
          "quantity_kind": null
        }
      },
      "sample": [
        {
          "sample_id": "uspto_yield:test:ID00000002",
          "dataset": "uspto_yield",
          "source_record_id": "ID00000002",
          "source_index": "2",
          "raw_reaction_smiles": "[C:1]([NH:5][NH:6][C:7]([C:12]#[N:13])([CH:9]1[CH2:11][CH2:10]1)[CH3:8])([CH3:4])([CH3:3])[CH3:2].[C:14]1(=O)CCCCC[CH2:15]1.C1(C(C)=O)CC1\u003e\u003e[C:1]([NH:5][NH:6][C:7]1([C:12]#[N:13])[CH2:8][CH2:15][CH2:14][CH2:10][CH2:11][CH2:9]1)([CH3:2])([CH3:3])[CH3:4]",
          "reaction_smiles": "CC(C)(C)NNC(C)(C#N)C1CC1.O=C1CCCCCC1\u003eCC(=O)C1CC1\u003eCC(C)(C)NNC1(C#N)CCCCCC1",
          "canonical_reaction_smiles": "CC(C)(C)NNC(C)(C#N)C1CC1.O=C1CCCCCC1\u003eCC(=O)C1CC1\u003eCC(C)(C)NNC1(C#N)CCCCCC1",
          "reactants": "CC(C)(C)NNC(C)(C#N)C1CC1.O=C1CCCCCC1",
          "reagents": "CC(=O)C1CC1",
          "products": "CC(C)(C)NNC1(C#N)CCCCCC1",
          "yield_pct": "95",
          "yield_measurement_type": "patent_reported_curated",
          "measurement_method": "text-mined yield curated by Minidis",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "catalyst": "",
          "base": "",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "test",
          "source": "USPTO 1976-Sep2016",
          "citation": "10.6084/m9.figshare.14414039.v1",
          "license_spdx": "MIT",
          "license_url": "https://opensource.org/license/mit",
          "provenance": "Minidis yield curation of the Schwaller/Lowe USPTO reaction corpus",
          "duplicate_group": "reaction:e0eadebda09a8232c052e964acfe924d586eef45562a52d0afcdf72f5f5cd086",
          "chemical_split_group": "reaction:ff5381835685f9ab52beed23e505b80fdcba0bbadb6560b53be5b9be52c67030",
          "conditions_json": "{}",
          "source_metadata_json": "{}"
        },
        {
          "sample_id": "uspto_yield:test:ID00000007",
          "dataset": "uspto_yield",
          "source_record_id": "ID00000007",
          "source_index": "7",
          "raw_reaction_smiles": "[O:1]1[CH2:18][CH:2]1[CH2:3][O:4][C:5]1[CH:10]=[CH:9][C:8]([C:11]2[CH2:12][CH2:13][C:14](=[O:17])[NH:15][N:16]=2)=[CH:7][CH:6]=1.[CH:19]([NH2:22])([CH3:21])[CH3:20]\u003eCO\u003e[OH:1][CH:2]([CH2:18][NH:22][CH:19]([CH3:21])[CH3:20])[CH2:3][O:4][C:5]1[CH:10]=[CH:9][C:8]([C:11]2[CH2:12][CH2:13][C:14](=[O:17])[NH:15][N:16]=2)=[CH:…",
          "reaction_smiles": "CC(C)N.O=C1CCC(c2ccc(OCC3CO3)cc2)=NN1\u003eCO\u003eCC(C)NCC(O)COc1ccc(C2=NNC(=O)CC2)cc1",
          "canonical_reaction_smiles": "CC(C)N.O=C1CCC(c2ccc(OCC3CO3)cc2)=NN1\u003eCO\u003eCC(C)NCC(O)COc1ccc(C2=NNC(=O)CC2)cc1",
          "reactants": "CC(C)N.O=C1CCC(c2ccc(OCC3CO3)cc2)=NN1",
          "reagents": "CO",
          "products": "CC(C)NCC(O)COc1ccc(C2=NNC(=O)CC2)cc1",
          "yield_pct": "100",
          "yield_measurement_type": "patent_reported_curated",
          "measurement_method": "text-mined yield curated by Minidis",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "catalyst": "",
          "base": "",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "test",
          "source": "USPTO 1976-Sep2016",
          "citation": "10.6084/m9.figshare.14414039.v1",
          "license_spdx": "MIT",
          "license_url": "https://opensource.org/license/mit",
          "provenance": "Minidis yield curation of the Schwaller/Lowe USPTO reaction corpus",
          "duplicate_group": "reaction:c8f96f74854c7d70d566be3bd0f237b82cc5c0ad33af6fbc7db1989e4c0fbc09",
          "chemical_split_group": "reaction:127d97526d469b2cd0340ab6015d222761ada2f782f4f0128bcd65f71d129988",
          "conditions_json": "{}",
          "source_metadata_json": "{}"
        },
        {
          "sample_id": "uspto_yield:test:ID00000008",
          "dataset": "uspto_yield",
          "source_record_id": "ID00000008",
          "source_index": "8",
          "raw_reaction_smiles": "Cl.[OH:2][C:3]1[CH:15]=[CH:14][CH:13]=[CH:12][C:4]=1[C:5]([CH2:7][CH2:8][C:9]([OH:11])=[O:10])=[O:6].[CH3:16]O\u003e\u003e[OH:2][C:3]1[CH:15]=[CH:14][CH:13]=[CH:12][C:4]=1[C:5]([CH2:7][CH2:8][C:9]([O:11][CH3:16])=[O:10])=[O:6]",
          "reaction_smiles": "CO.O=C(O)CCC(=O)c1ccccc1O\u003eCl\u003eCOC(=O)CCC(=O)c1ccccc1O",
          "canonical_reaction_smiles": "CO.O=C(O)CCC(=O)c1ccccc1O\u003eCl\u003eCOC(=O)CCC(=O)c1ccccc1O",
          "reactants": "CO.O=C(O)CCC(=O)c1ccccc1O",
          "reagents": "Cl",
          "products": "COC(=O)CCC(=O)c1ccccc1O",
          "yield_pct": "98",
          "yield_measurement_type": "patent_reported_curated",
          "measurement_method": "text-mined yield curated by Minidis",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "catalyst": "",
          "base": "",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "test",
          "source": "USPTO 1976-Sep2016",
          "citation": "10.6084/m9.figshare.14414039.v1",
          "license_spdx": "MIT",
          "license_url": "https://opensource.org/license/mit",
          "provenance": "Minidis yield curation of the Schwaller/Lowe USPTO reaction corpus",
          "duplicate_group": "reaction:79cf39671a5bb1b83b7860dc29af16d3616f45c8e8c63caa9aa5d8e02a66195c",
          "chemical_split_group": "reaction:94f7329a494efad8d5171324ba9f005f8b6c37493a7acc68d6315b12966b3172",
          "conditions_json": "{}",
          "source_metadata_json": "{}"
        },
        {
          "sample_id": "uspto_yield:test:ID00000013",
          "dataset": "uspto_yield",
          "source_record_id": "ID00000013",
          "source_index": "13",
          "raw_reaction_smiles": "BrBr.[OH-:3].[Na+].[C:5]([C:8]1[CH:9]=[CH:10][C:11]2[O:20][C:15]3=[N:16][CH:17]=[CH:18][CH:19]=[C:14]3[C:13]([CH3:22])([CH3:21])[C:12]=2[CH:23]=1)(=[O:7])C\u003eO.O1CCOCC1\u003e[CH3:21][C:13]1([CH3:22])[C:14]2[C:15](=[N:16][CH:17]=[CH:18][CH:19]=2)[O:20][C:11]2[CH:10]=[CH:9][C:8]([C:5]([OH:7])=[O:3])=[CH:23][C:12]1=2 |f:1.2|",
          "reaction_smiles": "CC(=O)c1ccc2c(c1)C(C)(C)c1cccnc1O2.[OH-]\u003eBrBr.C1COCCO1.O.[Na+]\u003eCC1(C)c2cc(C(=O)O)ccc2Oc2ncccc21",
          "canonical_reaction_smiles": "CC(=O)c1ccc2c(c1)C(C)(C)c1cccnc1O2.[OH-]\u003eBrBr.C1COCCO1.O.[Na+]\u003eCC1(C)c2cc(C(=O)O)ccc2Oc2ncccc21",
          "reactants": "CC(=O)c1ccc2c(c1)C(C)(C)c1cccnc1O2.[OH-]",
          "reagents": "BrBr.C1COCCO1.O.[Na+]",
          "products": "CC1(C)c2cc(C(=O)O)ccc2Oc2ncccc21",
          "yield_pct": "78.6",
          "yield_measurement_type": "patent_reported_curated",
          "measurement_method": "text-mined yield curated by Minidis",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "catalyst": "",
          "base": "",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "test",
          "source": "USPTO 1976-Sep2016",
          "citation": "10.6084/m9.figshare.14414039.v1",
          "license_spdx": "MIT",
          "license_url": "https://opensource.org/license/mit",
          "provenance": "Minidis yield curation of the Schwaller/Lowe USPTO reaction corpus",
          "duplicate_group": "reaction:a7fb493995d9c7fdd7337e383b844d169b0ca8a40d001c9b058d66d8a7864a97",
          "chemical_split_group": "reaction:752d4fec6ebce0c16744b3e94397896752468c2730fc6555c5f13383ce3c9e32",
          "conditions_json": "{}",
          "source_metadata_json": "{}"
        },
        {
          "sample_id": "uspto_yield:test:ID00000014",
          "dataset": "uspto_yield",
          "source_record_id": "ID00000014",
          "source_index": "14",
          "raw_reaction_smiles": "[N:1]1[CH:6]=[CH:5][CH:4]=[C:3]([CH2:7][OH:8])[CH:2]=1.[CH3:9][S:10][C:11]1[CH:16]=[CH:15][C:14]([N:17]=[C:18]=[O:19])=[CH:13][CH:12]=1\u003eC1N2CCN(CC2)C1.C1C=CC=CC=1\u003e[CH3:9][S:10][C:11]1[CH:12]=[CH:13][C:14]([NH:17][C:18](=[O:19])[O:8][CH2:7][C:3]2[CH:2]=[N:1][CH:6]=[CH:5][CH:4]=2)=[CH:15][CH:16]=1",
          "reaction_smiles": "CSc1ccc(N=C=O)cc1.OCc1cccnc1\u003eC1CN2CCN1CC2.c1ccccc1\u003eCSc1ccc(NC(=O)OCc2cccnc2)cc1",
          "canonical_reaction_smiles": "CSc1ccc(N=C=O)cc1.OCc1cccnc1\u003eC1CN2CCN1CC2.c1ccccc1\u003eCSc1ccc(NC(=O)OCc2cccnc2)cc1",
          "reactants": "CSc1ccc(N=C=O)cc1.OCc1cccnc1",
          "reagents": "C1CN2CCN1CC2.c1ccccc1",
          "products": "CSc1ccc(NC(=O)OCc2cccnc2)cc1",
          "yield_pct": "95",
          "yield_measurement_type": "patent_reported_curated",
          "measurement_method": "text-mined yield curated by Minidis",
          "temperature_c": "",
          "time_hours": "",
          "solvent": "",
          "catalyst": "",
          "base": "",
          "selectivity": "",
          "mass_ion_count": "",
          "reaction_class": "",
          "screen_id": "",
          "notebook_id": "",
          "upstream_split": "test",
          "source": "USPTO 1976-Sep2016",
          "citation": "10.6084/m9.figshare.14414039.v1",
          "license_spdx": "MIT",
          "license_url": "https://opensource.org/license/mit",
          "provenance": "Minidis yield curation of the Schwaller/Lowe USPTO reaction corpus",
          "duplicate_group": "reaction:f133701458f7fc2a0e2dc10bd4aab7b74e0acda59d3e26f08be66c353745bc5b",
          "chemical_split_group": "reaction:91f527d075ad8f47d14061ae2262e12f31a8f9e50abf716b84b34bf8ecb0df91",
          "conditions_json": "{}",
          "source_metadata_json": "{}"
        }
      ],
      "split_counts": {},
      "null_counts": {
        "sample_id": 0,
        "dataset": 0,
        "source_record_id": 0,
        "source_index": 0,
        "raw_reaction_smiles": 0,
        "reaction_smiles": 0,
        "canonical_reaction_smiles": 0,
        "reactants": 0,
        "reagents": 36311,
        "products": 0,
        "yield_pct": 0,
        "yield_measurement_type": 0,
        "measurement_method": 0,
        "temperature_c": 526468,
        "time_hours": 526468,
        "solvent": 526468,
        "catalyst": 526468,
        "base": 526468,
        "selectivity": 526468,
        "mass_ion_count": 526468,
        "reaction_class": 526468,
        "screen_id": 526468,
        "notebook_id": 526468,
        "upstream_split": 0,
        "source": 0,
        "citation": 0,
        "license_spdx": 0,
        "license_url": 0,
        "provenance": 0,
        "duplicate_group": 0,
        "chemical_split_group": 0,
        "conditions_json": 0,
        "source_metadata_json": 0
      },
      "target_summaries": {
        "yield_pct": {
          "kind": "numeric",
          "count": 526468,
          "min": 6e-08,
          "max": 100.0,
          "mean": 65.01627494960769
        }
      },
      "reaction_column": "reaction_smiles",
      "reaction_text": "CC(C)(C)NNC(C)(C#N)C1CC1.O=C1CCCCCC1\u003eCC(=O)C1CC1\u003eCC(C)(C)NNC1(C#N)CCCCCC1",
      "depiction": "_static/catalog-reactions/yield-uspto_yield.svg"
    }
  ]
}
