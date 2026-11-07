# agree_fp vs paper VoteSimilarity formula

**Paper (eq. 1):** `VoteSimilarity(i,j) = (#agreements − #disagreements) / TotalMutualVotes`  
(Y/N agreements; abstentions/non-votes excluded from mutual votes.)

**Production `agree_fp`:** column `agree` from Voeten `AgreementScores.csv` (FP-bridged UNGA roll calls), merged in harmonize — **not** recomputed in-repo from the raw UN CSV.

**Roll-call check:** `vote_similarity_dyad_year.parquet` applies the signed formula to `data/raw/UN/raw_votes/…` (all coded roll calls). On 2012–2024 dyads, `agree_fp` matches `(vote_similarity + 1) / 2` closely (Spearman ~ 0.94) but not exactly: Voeten uses the **FP** vote universe and precomputed dyad scores.

**For thesis text:** cite Voeten FP agreement as implementing the same *net agreement rate* logic; use roll-call ETL when you need topic-specific or session-exact recomputation.
