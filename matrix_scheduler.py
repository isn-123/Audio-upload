#!/usr/bin/env python3
"""
Matrix Scheduler: Parses state.json or custom queue strings into dynamic runner tasks
for GitHub Actions parallel matrix execution and state auto-advancement.
"""

import os
import sys
import json
import argparse
import re

def parse_queue_string(queue_str, state):
    """
    Parse strings like: 'Shadow Slave:2x50, Reverend Insanity:2x50'
    or 'Kidnapped Dragons:3x30'
    """
    runners = []
    runner_id = 1
    
    # Split by comma
    parts = [p.strip() for p in queue_str.split(",") if p.strip()]
    
    for part in parts:
        # Match 'Novel Name:2x50' or 'Novel Name: 2 x 50' or 'Novel Name: 50'
        m = re.match(r"^([^:]+):(?:(\d+)\s*[xX]\s*(\d+)|(\d+))$", part)
        if m:
            novel_raw = m.group(1).strip()
            # Match against state novels (case-insensitive substring)
            matched_novel = None
            for n_name in state.get("novels", {}).keys():
                if novel_raw.lower() in n_name.lower() or n_name.lower() in novel_raw.lower():
                    matched_novel = n_name
                    break
            if not matched_novel:
                matched_novel = novel_raw

            if m.group(2) and m.group(3):
                num_runners = int(m.group(2))
                cpv = int(m.group(3))
            else:
                num_runners = 1
                cpv = int(m.group(4))
        else:
            # Fallback if no colon
            matched_novel = part
            num_runners = 1
            cpv = 50

        # Get start episode from state
        novel_state = state.get("novels", {}).get(matched_novel, {})
        start_ep = novel_state.get("next_start_episode", 1)

        full_range = f"{start_ep}-{start_ep + (num_runners * cpv) - 1}"
        for b in range(num_runners):
            b_start = start_ep + (b * cpv)
            b_end = b_start + cpv - 1
            runners.append({
                "runner_id": runner_id,
                "novel": matched_novel,
                "chapters": f"{b_start}-{b_end}",
                "start_chapter": b_start,
                "end_chapter": b_end,
                "count": cpv,
                "batch_label": f"{b+1}/{num_runners}",
                "part_num": b + 1,
                "total_parts": num_runners,
                "full_chapter_range": full_range
            })
            runner_id += 1

    return runners

def get_runners_from_state(state):
    """Parse schedule_matrix from state.json"""
    matrix = state.get("schedule_matrix", [])
    if not matrix:
        # Fallback to active novel
        active = state.get("active_novel", "Shadow Slave")
        matrix = [{"novel": active, "runners": 2, "chapters_per_video": 50}]

    runners = []
    runner_id = 1

    for item in matrix:
        novel = item.get("novel")
        num_runners = item.get("runners", 1)
        cpv = item.get("chapters_per_video", 50)

        novel_state = state.get("novels", {}).get(novel, {})
        start_ep = novel_state.get("next_start_episode", 1)

        full_range = f"{start_ep}-{start_ep + (num_runners * cpv) - 1}"
        for b in range(num_runners):
            b_start = start_ep + (b * cpv)
            b_end = b_start + cpv - 1
            runners.append({
                "runner_id": runner_id,
                "novel": novel,
                "chapters": f"{b_start}-{b_end}",
                "start_chapter": b_start,
                "end_chapter": b_end,
                "count": cpv,
                "batch_label": f"{b+1}/{num_runners}",
                "part_num": b + 1,
                "total_parts": num_runners,
                "full_chapter_range": full_range
            })
            runner_id += 1

    return runners

def get_manual_runner(novel_query, chapters, count, state, num_runners=None):
    """Generates runner(s) for a manual trigger of a specific novel / chapters."""
    matched_novel = None
    for n_name in state.get("novels", {}).keys():
        if novel_query.lower() in n_name.lower() or n_name.lower() in novel_query.lower():
            matched_novel = n_name
            break
    if not matched_novel:
        matched_novel = novel_query

    novel_state = state.get("novels", {}).get(matched_novel, {})
    default_cpv = novel_state.get("chapters_per_video") or novel_state.get("daily_count", 50)
    cpv = count if (count and count > 0) else default_cpv

    # Check schedule_matrix for configured runners if not explicitly provided
    configured_runners = 1
    for s_item in state.get("schedule_matrix", []):
        if s_item.get("novel", "").lower() == matched_novel.lower() and s_item.get("runners", 0) > 0:
            configured_runners = s_item.get("runners")
            break

    total_runners = num_runners if (num_runners and num_runners > 0) else configured_runners

    if chapters and chapters.strip():
        ch_str = chapters.strip()
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", ch_str)
        if m:
            s_ch = int(m.group(1))
            e_ch = int(m.group(2))
            calc_count = e_ch - s_ch + 1
            if total_runners > 1 and calc_count > total_runners:
                per_runner = calc_count // total_runners
                runners = []
                cur = s_ch
                full_range = f"{s_ch}-{e_ch}"
                for r_idx in range(total_runners):
                    r_start = cur
                    r_end = (cur + per_runner - 1) if r_idx < total_runners - 1 else e_ch
                    runners.append({
                        "runner_id": r_idx + 1,
                        "novel": matched_novel,
                        "chapters": f"{r_start}-{r_end}",
                        "start_chapter": r_start,
                        "end_chapter": r_end,
                        "count": r_end - r_start + 1,
                        "batch_label": f"{r_idx + 1}/{total_runners}",
                        "part_num": r_idx + 1,
                        "total_parts": total_runners,
                        "full_chapter_range": full_range
                    })
                    cur = r_end + 1
                return runners
            else:
                return [{
                    "runner_id": 1,
                    "novel": matched_novel,
                    "chapters": ch_str,
                    "start_chapter": s_ch,
                    "end_chapter": e_ch,
                    "count": calc_count if calc_count > 0 else cpv,
                    "batch_label": "Manual" if total_runners <= 1 else f"1/{total_runners}",
                    "part_num": 1,
                    "total_parts": total_runners,
                    "full_chapter_range": ch_str
                }]
        else:
            return [{
                "runner_id": 1,
                "novel": matched_novel,
                "chapters": ch_str,
                "start_chapter": 0,
                "end_chapter": 0,
                "count": cpv,
                "batch_label": "Manual",
                "part_num": 1,
                "total_parts": total_runners,
                "full_chapter_range": ch_str
            }]
    else:
        start_ep = novel_state.get("next_start_episode", 1)
        runners = []
        full_range = f"{start_ep}-{start_ep + (total_runners * cpv) - 1}"
        for b in range(total_runners):
            b_start = start_ep + (b * cpv)
            b_end = b_start + cpv - 1
            runners.append({
                "runner_id": b + 1,
                "novel": matched_novel,
                "chapters": f"{b_start}-{b_end}",
                "start_chapter": b_start,
                "end_chapter": b_end,
                "count": cpv,
                "batch_label": f"{b + 1}/{total_runners}",
                "part_num": b + 1,
                "total_parts": total_runners,
                "full_chapter_range": full_range
            })
        return runners

def advance_state_pointers(runners, state_path="state.json"):
    """Update state.json with the next start chapter for each novel after batch run."""
    if not os.path.exists(state_path):
        return
    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    for r in runners:
        if r.get("batch_label") == "Manual" and (not r.get("end_chapter") or r.get("start_chapter") == 0):
            # Skip advancing pointers for arbitrary missed chapter selections (e.g. 3, 8, 13)
            continue
        novel = r.get("novel")
        end_ch = r.get("end_chapter", 0)
        if novel in state.get("novels", {}):
            current_next = state["novels"][novel].get("next_start_episode", 1)
            # Advance if this runner finished beyond current
            if end_ch + 1 > current_next:
                state["novels"][novel]["next_start_episode"] = end_ch + 1
                print(f"[✓] Advanced {novel} next_start_episode -> {end_ch + 1}")

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Matrix Scheduler for Multi-Novel Runners.")
    parser.add_argument("-n", "--novel", default="", help="Target novel name for manual run")
    parser.add_argument("-c", "--chapters", default="", help="Specific chapters for manual run (e.g. '1-50', '3, 8, 13')")
    parser.add_argument("-k", "--count", type=int, default=0, help="Chapters per video for manual run")
    parser.add_argument("-r", "--runners", type=int, default=0, help="Number of parallel runners for manual run")
    parser.add_argument("--queue", default="", help="Custom queue string (e.g. 'Shadow Slave:2x50, Reverend Insanity:2x50')")
    parser.add_argument("--mode", default="audio_only", choices=["audio_only", "part_audio", "part_render", "stitch_only", "full"], help="Pipeline execution mode")
    parser.add_argument("--advance", action="store_true", help="Advance state.json after runners finish")
    parser.add_argument("--github-output", action="store_true", help="Export to GITHUB_OUTPUT for GitHub Actions matrix")
    args = parser.parse_args()

    state_path = "state.json"
    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    if args.mode == "stitch_only":
        novel_tgt = args.novel.strip() or state.get("active_novel", "Shadow Slave")
        runners = [{
            "runner_id": 1,
            "novel": novel_tgt,
            "chapters": args.chapters.strip(),
            "start_chapter": 0,
            "end_chapter": 0,
            "count": args.count or 0,
            "batch_label": "Master Stitch",
            "part_num": 1,
            "total_parts": 1,
            "full_chapter_range": args.chapters.strip(),
            "mode": "stitch_only"
        }]
    elif args.novel.strip():
        runners = get_manual_runner(args.novel.strip(), args.chapters.strip(), args.count, state, num_runners=args.runners)
    elif args.queue.strip():
        runners = parse_queue_string(args.queue.strip(), state)
    else:
        runners = get_runners_from_state(state)

    for r in runners:
        if "mode" not in r:
            r["mode"] = args.mode

    if args.advance:
        advance_state_pointers(runners, state_path)
        return

    print(f"📋 Generated {len(runners)} Independent Runners:")
    for r in runners:
        print(f"   🏃 Runner #{r['runner_id']}: {r['novel']} (Ch {r['chapters']}) [{r['batch_label']}]")

    json_str = json.dumps({"include": runners})

    if args.github_output:
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if gh_out:
            with open(gh_out, "a") as f:
                f.write(f"matrix={json_str}\n")
                f.write(f"count={len(runners)}\n")
            print(f"[✓] Exported matrix JSON to GITHUB_OUTPUT")

    # Also print JSON to stdout
    print("\n--- MATRIX JSON ---")
    print(json_str)

if __name__ == "__main__":
    main()
