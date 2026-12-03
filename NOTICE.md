# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `bettermpnn/LICENSE` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| BetterMPNN | MIT | upstream BetterMPNN repository | vendored; licence text in `bettermpnn/LICENSE` |
| ProteinMPNN (dauparas/ProteinMPNN) | MIT | https://github.com/dauparas/ProteinMPNN | licence text in `third_party/ProteinMPNN-LICENSE-MIT.txt`; weights come from the MIT-licensed repository |
| Protenix (bytedance/Protenix) | Apache-2.0 (code and weights, per its README) | https://github.com/bytedance/Protenix | licence text in `third_party/Protenix-LICENSE-Apache-2.0.txt` |
