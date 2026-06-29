# cls

python -u pipeline_scores_router.py train \
    --data router_question_responses_label_rm_scores.jsonl \
    --out_dir router_bundle 2>&1 | tee router_bundle.log