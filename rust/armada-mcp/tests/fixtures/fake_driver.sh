#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_DRIVER_LOG"
echo "DRY RUN"
