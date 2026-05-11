#!/bin/bash
# Usage: ./scripts/ingest_pdf.sh path/to/file.pdf [strategy]
# Strategy: fixed_size | recursive (default) | semantic

PDF=$1
STRATEGY=${2:-recursive}

if [ -z "$PDF" ]; then
    echo "Usage: $0 <path/to/file.pdf> [strategy]"
    exit 1
fi

echo "Ingesting $PDF with strategy: $STRATEGY"
curl -s -X POST http://localhost:8000/ingest \
  -F "file=@$PDF" \
  -F "chunk_strategy=$STRATEGY" \
  | python3 -m json.tool
