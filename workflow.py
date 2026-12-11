import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from autogen_agentchat.messages import TextMessage
from autogen_core import CancellationToken

from story_agents import build_agents, build_model_client

MAX_REVISION_ROUNDS = 2


def extract_json(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    return json.loads(text)


def get_age_range(age: int) -> str:
    return f"{max(3, age - 1)}-{age + 1}"


def filter_sensitive_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    allowed_child_fields = {
        "first_name",
        "age",
        "interests",
        "favorite_character",
        "reading_level",
    }
    cleaned = dict(payload)
    if isinstance(cleaned.get("child"), dict):
        cleaned["child"] = {
            k: v for k, v in cleaned["child"].items() if k in allowed_child_fields
        }
    return cleaned


async def send_to_agent(agent, content: str) -> str:
    result = await agent.on_messages(
        [TextMessage(content=content, source="workflow_manager")],
        cancellation_token=CancellationToken(),
    )
    return result.chat_message.content


def write_interaction_log(log_dir: Path, story_id: str, entries: List[str]) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{story_id}_interaction.log"
    header = f"=== Story Generation Log | story_id: {story_id} | {datetime.now().isoformat()} ===\n\n"
    log_path.write_text(header + "\n\n".join(entries) + "\n", encoding="utf-8")
    return log_path


def format_log_entry(step_name: str, agent_name: str, data: Any) -> str:
    body = json.dumps(data, ensure_ascii=False, indent=2) if isinstance(data, (dict, list)) else str(data)
    return f"[{step_name}] ({agent_name})\n{'-' * 50}\n{body}"


async def generate_story(input_data: Dict[str, Any], log_dir: Path) -> Dict[str, Any]:
    safe_input = filter_sensitive_fields(input_data)
    story_id = str(safe_input.get("story_id", "story_01"))
    child_age = int(safe_input.get("child", {}).get("age", 7))

    model_client = build_model_client()
    author, editor, storyteller = build_agents(model_client)

    log_entries: List[str] = [format_log_entry("INPUT", "User", safe_input)]
    scored_drafts: List[Dict[str, Any]] = []

    try:
        draft_request = (
            "بر اساس مشخصات زیر، پیش‌نویس اولیه داستان کودک را بنویس:\n"
            f"{json.dumps(safe_input, ensure_ascii=False, indent=2)}"
        )
        current_draft = extract_json(await send_to_agent(author, draft_request))
        log_entries.append(format_log_entry("AUTHOR_INITIAL_DRAFT", "Author", current_draft))

        approved_draft = None
        for attempt in range(MAX_REVISION_ROUNDS + 1):
            word_count = len(current_draft.get("story", "").split())
            review_request = (
                "این پیش‌نویس را بر اساس مشخصات ورودی بررسی و ارزیابی کن.\n"
                f"تعداد کلمات فعلی: {word_count}\n\n"
                f"ورودی:\n{json.dumps(safe_input, ensure_ascii=False, indent=2)}\n\n"
                f"پیش‌نویس:\n{json.dumps(current_draft, ensure_ascii=False, indent=2)}"
            )
            review = extract_json(await send_to_agent(editor, review_request))
            log_entries.append(format_log_entry(f"EDITOR_REVIEW_ROUND_{attempt}", "Editor", review))

            scored_drafts.append(
                {"draft": current_draft, "score": int(review.get("score", 0))}
            )

            if review.get("status") == "APPROVED":
                approved_draft = current_draft
                break

            if attempt < MAX_REVISION_ROUNDS:
                revise_request = (
                    "ویراستار این پیش‌نویس را نیازمند اصلاح تشخیص داد.\n"
                    f"ایرادها:\n{json.dumps(review.get('issues', []), ensure_ascii=False)}\n"
                    f"بازخورد قابل اجرا:\n{review.get('actionable_feedback', '')}\n\n"
                    "داستان را با رفع تمام این موارد بازنویسی کن."
                )
                current_draft = extract_json(await send_to_agent(author, revise_request))
                log_entries.append(
                    format_log_entry(f"AUTHOR_REVISION_{attempt + 1}", "Author", current_draft)
                )

        if approved_draft is None:
            best = max(scored_drafts, key=lambda x: x["score"])
            approved_draft = best["draft"]
            log_entries.append(
                format_log_entry(
                    "FALLBACK_SELECTION",
                    "WorkflowManager",
                    {"selected_score": best["score"]},
                )
            )

        narrate_request = (
            "داستان زیر توسط ویراستار تأیید شده است. آن را بدون تغییر در خط داستانی، شخصیت‌ها، "
            "پیام اصلی و ایمنی محتوا به روایتی گرم و مناسب بلندخوانی تبدیل کن.\n\n"
            f"مشخصات کودک:\n{json.dumps(safe_input.get('child', {}), ensure_ascii=False, indent=2)}\n\n"
            f"داستان تأییدشده:\n{json.dumps(approved_draft, ensure_ascii=False, indent=2)}"
        )
        narrated = extract_json(await send_to_agent(storyteller, narrate_request))
        log_entries.append(format_log_entry("STORYTELLER_OUTPUT", "Storyteller", narrated))

        final_audit_request = (
            "نسخه نهایی داستان‌گو را از نظر حفظ محتوا، رعایت محدودیت‌ها و ایمنی بررسی کن.\n\n"
            f"ورودی:\n{json.dumps(safe_input, ensure_ascii=False, indent=2)}\n\n"
            f"نسخه داستان‌گو:\n{json.dumps(narrated, ensure_ascii=False, indent=2)}"
        )
        final_audit = extract_json(await send_to_agent(editor, final_audit_request))
        log_entries.append(format_log_entry("EDITOR_FINAL_CHECK", "Editor", final_audit))

        final_story = narrated
        if final_audit.get("status") != "APPROVED":
            fix_request = (
                "ویراستار در بررسی نهایی این موارد را گزارش کرد:\n"
                f"{final_audit.get('actionable_feedback', '')}\n"
                "لطفاً نسخه بلندخوانی را با رفع این نکات اصلاح کن."
            )
            final_story = extract_json(await send_to_agent(storyteller, fix_request))
            log_entries.append(format_log_entry("STORYTELLER_FINAL_FIX", "Storyteller", final_story))

        output_payload = {
            "story_id": story_id,
            "title": final_story.get("title", approved_draft.get("title", "")),
            "story": final_story.get("story", approved_draft.get("story", "")),
            "moral": final_story.get(
                "moral",
                safe_input.get("story_request", {}).get("moral", ""),
            ),
            "age_range": get_age_range(child_age),
        }

        log_entries.append(format_log_entry("FINAL_OUTPUT", "WorkflowManager", output_payload))
        write_interaction_log(log_dir, story_id, log_entries)
        return output_payload
    finally:
        await model_client.close()
