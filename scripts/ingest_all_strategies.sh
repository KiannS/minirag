#!/bin/bash
# Ingest a PDF with all three chunking strategies.
# This is needed before running the evaluation.
# Usage: ./scripts/ingest_all_strategies.sh path/to/file.pdf

PDF=$1

if [ -z "$PDF" ]; then
    echo "Usage: $0 <path/to/file.pdf>"
    exit 1
fi

for STRATEGY in fixed_size recursive semantic; do
    echo ""
    echo "=== Ingesting with strategy: $STRATEGY ==="
    curl -s -X POST http://localhost:8000/ingest \
      -F "file=@$PDF" \
      -F "chunk_strategy=$STRATEGY" \
      | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'  status: {d[\"status\"]}, chunks: {d.get(\"num_chunks\",\"?\")}')"
done

echo ""
echo "Done. Now run: curl -X POST http://localhost:8000/eval/run"
