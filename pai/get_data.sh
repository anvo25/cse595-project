#!/bin/bash
# Fetch only what the subset needs: the 134 COCO val2014 images (POPE + CHAIR) and the COCO 2014 annotations for CHAIR.
#   PAI_DATA=/scratch/.../pai_data bash get_data.sh      # default: ./data
set -euo pipefail
cd "$(dirname "$0")"
D=${PAI_DATA:-$PWD/data}; mkdir -p "$D/val2014" "$D/chair_ann"
{ for v in random popular adversarial; do python3 -c "import json,sys; [print(json.loads(l)['image']) for l in open(sys.argv[1])]" subset/pope_${v}_500.jsonl; done
  tail -n +2 subset/chair_50_ids.csv | tr -d '\r' | cut -d, -f2; } | sort -u > "$D/images_needed.txt"
while read -r f; do
  [ -s "$D/val2014/$f" ] || curl -sSf -o "$D/val2014/$f" "http://images.cocodataset.org/val2014/$f"
done < "$D/images_needed.txt"
echo "images: $(ls "$D/val2014" | wc -l)"
if [ ! -s "$D/annotations/instances_val2014.json" ]; then
  curl -sSfL -o "$D/annotations_trainval2014.zip" http://images.cocodataset.org/annotations/annotations_trainval2014.zip
  unzip -q -o "$D/annotations_trainval2014.zip" -d "$D" annotations/instances_val2014.json annotations/instances_train2014.json \
        annotations/captions_val2014.json annotations/captions_train2014.json
fi
# PAI's chair.py wants train+val captions (2014) and instances named 2017; the 2014 train+val pair has the same annotations.
cd "$D/chair_ann"
ln -sf ../annotations/captions_val2014.json captions_val2014.json
ln -sf ../annotations/captions_train2014.json captions_train2014.json
ln -sf ../annotations/instances_val2014.json instances_val2017.json
ln -sf ../annotations/instances_train2014.json instances_train2017.json
echo "annotations ready in $D/chair_ann"
