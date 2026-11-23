python ./evaluate_localization.py \
  --predictions /home/pengshun/PiPCount-SAM3/exp/test_rec8k_pipcount/predictions.json \
  --annotations /home/pengshun/datasets/REC-8K/test_split_expanded_by_class.json \
  --radius-px 16 \
  --output /home/pengshun/PiPCount-SAM3/exp/test_rec8k_pipcount/localization_metrics_r16_test.json