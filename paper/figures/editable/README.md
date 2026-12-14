# Editable StepJEPA figures

The manuscript uses the PDF files in the parent directory. These SVGs retain editable labels. Use Tinos for text and STIXGeneral for equations.

- **Fig. 2** uses an independent stepping-stone rollout without artificial occlusion. The selected decision is environment 102 at step 105, with rollout seed 611 and terrain seed 20260910. The memory image shows the root mean square across 64 recurrent channels. The query windows use the foothold coordinates that the online student received.
- **Fig. 5** uses the same decision as Fig. 2. The bars show the 29 action means recorded during the rollout and verified by offline replay. The embedded G1 rendering shows the pose observed before the action.
- **Fig. 7** uses the values in `closed_loop_comparison.csv`. Tables II and III supply the reported percentages. The four Stage 1 locomotion values are approximate, recovered to one decimal place from vector bar heights in the original Fig. 7(a) at commit `0181c04`. They do not enter the Stage 2 differences. Narrow-stone squares show aggregate arrival counts out of 256 trials, grouped by outcome.

The qualitative examples in Fig. 4 come from separate closed-loop rollouts with a fixed half-image occluder, rollout seed 611 and terrain generator seed 20260910. The rows show environment 104 at step 300, environment 189 at step 100, and environment 47 at step 195. The reported reconstruction errors describe individual windows. Table I retains the original held-out evaluation.
