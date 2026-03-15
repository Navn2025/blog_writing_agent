from __future__ import annotations
import operator
from typing import List,Annotated,TypedDict,Literal,Optional
from pydantic import BaseModel,Field
from langgraph.graph import StateGraph,END,START
from langgraph.types import Send
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage,SystemMessage
from dotenv import load_dotenv
load_dotenv()
from langchain_tavily import TavilySearch
import httpx
import requests

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3–6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # keep if Tavily provides; DO NOT rely on it
    snippet: Optional[str] = None
    source: Optional[str] = None

class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)

class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)

class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str

llm=ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
)

ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3–10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
"""
def router_node(state: State) -> dict:
    
    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision = decider.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}"),
        ]
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


def tavily_search(query: str, max_results: int = 5) -> List[dict]:

    tool = TavilySearch(max_results=max_results)

    results = tool.invoke({"query": query})

    normalized: List[dict] = []

    for r in results.get("results", []):
        normalized.append({
            "title": r.get("title") or "",
            "url": r.get("url") or "",
            "published_at": r.get("published_at") or "",
            "snippet": r.get("snippet") or r.get("content") or "",
            "source": r.get("source") or "",
        })

    return normalized


RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.
"""
def research_node(state: State) -> dict:

    # take the first 10 queries from state
    queries = (state.get("queries", []) or [])
    max_results = 6

    raw_results: List[dict] = []

    for q in queries:
        raw_results.extend(tavily_search(q, max_results=max_results))

    if not raw_results:
        return {"evidence": []}

    extractor = llm.with_structured_output(EvidencePack)
    pack = extractor.invoke(
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(content=f"Raw results:\n{raw_results}"),
        ]
    )

    # Deduplicate by URL
    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e

    return {"evidence": list(dedup.values())}


ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5-9 sections (tasks) suitable for the topic and audience.
- Total target words across all tasks must be between 1400 and 2400.
- Each task must include:
  1) goal (1 sentence)
  2) 3-6 bullets that are concrete, specific, and non-overlapping
  3) target word count 450-550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources"
    and includes only what can be supported.

Output must strictly match the Plan schema.
"""

def plan_size_ok(plan: Plan) -> bool:
    task_count = len(plan.tasks)
    total_target_words = sum(t.target_words for t in plan.tasks)
    return 5 <= task_count <= 9 and 1400 <= total_target_words <= 2400

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)

    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")
    feedback = ""
    plan = None

    for _ in range(3):
        plan = planner.invoke(
            [
                SystemMessage(content=ORCH_SYSTEM),
                HumanMessage(
                    content=(
                        f"Topic: {state['topic']}\n"
                        f"Mode: {mode}\n\n"
                        f"Evidence (ONLY use for fresh claims; may be empty):\n"
                        f"{[e.model_dump() for e in evidence][:16]}\n\n"
                        f"{feedback}"
                    )
                ),
            ]
        )

        if plan_size_ok(plan):
            return {"plan": plan}

        task_count = len(plan.tasks)
        total_target_words = sum(t.target_words for t in plan.tasks)
        feedback = (
            "RETRY REQUIRED: previous plan failed length constraints.\n"
            f"It had {task_count} tasks and {total_target_words} total target words.\n"
            "Return 6-8 tasks with total target words between 1600 and 2200.\n"
            "Do not return fewer than 5 tasks.\n"
        )

    print("Planner could not satisfy size constraints after retries; using best effort plan.")
    return {"plan": plan}


# 6) Fanout
# -----------------------------
def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]


# -----------------------------
# 7) Worker (write one section)
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (+/-15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URLs.
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

def word_count(text: str) -> int:
    return len((text or "").split())

def worker_node(payload: dict) -> dict:
    
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    topic = payload["topic"]
    mode = payload.get("mode", "closed_book")

    bullets_text = "\n- " + "\n- ".join(task.bullets)

    evidence_text = ""
    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
            for e in evidence[:20]
        )

    response = llm.invoke([
        SystemMessage(content=WORKER_SYSTEM),
        HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {topic}\n"
                    f"Mode: {mode}\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n"
                )        ),
    ])

    content = response.content

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )

    section_md = content.strip()

    min_words = max(90, int(task.target_words * 0.7))
    if word_count(section_md) < min_words:
        rewrite = llm.invoke([
            SystemMessage(
                content=(
                    "Expand the section while preserving its heading and technical accuracy. "
                    "Keep citations and code if present. "
                    "Do not change topic or section title."
                )
            ),
            HumanMessage(
                content=(
                    f"Target words: {task.target_words}\n"
                    f"Minimum acceptable words: {min_words}\n\n"
                    f"Current draft:\n{section_md}"
                )
            ),
        ])

        rewrite_content = rewrite.content
        if isinstance(rewrite_content, list):
            rewrite_content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in rewrite_content
            )

        rewritten_md = rewrite_content.strip()
        if word_count(rewritten_md) > word_count(section_md):
            section_md = rewritten_md

    return {"sections": [(task.id, section_md)]}


def merge_content(state:State) -> dict :
    plan=state['plan']

    ordered_sections=[md for _,md in sorted(state['sections'], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections)
    merged_md = f"# {plan.blog_title}\n\n{body}"
    return {"merged_md": merged_md}

DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog.

Rules:
- Max 10 images total.
- Each image must materially improve understanding (diagram/flow/table-like visual).
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]].
- If no images needed: md_with_placeholders must equal input and images=[].
- Avoid decorative images; prefer technical diagrams with short labels.
Return strictly GlobalImagePlan.
"""

def extract_section_headings(markdown: str) -> List[str]:
    return [line.strip() for line in markdown.splitlines() if line.startswith("## ")]

def build_image_planning_input(markdown: str, max_chars: int = 6000) -> str:
    headings = [line.strip() for line in markdown.splitlines() if line.lstrip().startswith("#")]
    heading_block = "\n".join(dict.fromkeys(h for h in headings if h))
    excerpt = markdown[:max_chars].strip()

    if len(markdown) > max_chars:
        excerpt = f"{excerpt}\n\n[Truncated for image planning.]"

    if heading_block:
        return f"Headings:\n{heading_block}\n\nBody excerpt:\n{excerpt}"

    return excerpt

def image_plan_is_valid(original_md: str, candidate_md: str) -> bool:
    if not candidate_md.strip():
        return False

    if len(candidate_md) < int(len(original_md) * 0.85):
        return False

    original_headings = extract_section_headings(original_md)
    candidate_headings = extract_section_headings(candidate_md)

    if not original_headings:
        return True

    search_start = 0
    for heading in original_headings:
        try:
            found_at = candidate_headings.index(heading, search_start)
        except ValueError:
            return False
        search_start = found_at + 1

    return True

def inject_placeholders_from_headings(markdown: str, image_count: int) -> str:
    if image_count <= 0:
        return markdown

    lines = markdown.splitlines()
    heading_indexes = [i for i, line in enumerate(lines) if line.startswith("## ")]
    slots = min(image_count, 10)

    if not heading_indexes:
        suffix = "\n\n".join(f"[[IMAGE_{i}]]" for i in range(1, slots + 1))
        return f"{markdown.rstrip()}\n\n{suffix}\n"

    inserted = 0
    offset = 0
    for idx in heading_indexes:
        if inserted >= slots:
            break

        insertion_line = idx + 1 + offset
        lines[insertion_line:insertion_line] = ["", f"[[IMAGE_{inserted + 1}]]", ""]
        inserted += 1
        offset += 3

    while inserted < slots:
        lines.extend(["", f"[[IMAGE_{inserted + 1}]]", ""])
        inserted += 1

    return "\n".join(lines)

def decide_images(state:State) ->dict:
    planner=llm.with_structured_output(GlobalImagePlan)
    merged_md=state['merged_md']
    plan=state['plan']
    assert plan is not None

    try:
        image_plan=planner.invoke([
                SystemMessage(content=DECIDE_IMAGES_SYSTEM),
                HumanMessage(
                    content=(
                        f"Blog kind: {plan.blog_kind}\n"
                        f"Topic: {state['topic']}\n\n"
                        "Insert placeholders + propose image prompts.\n\n"
                        f"{build_image_planning_input(merged_md)}"
                    )
                ),
            ])
    except httpx.HTTPError as exc:
        print(f"Image planning skipped due to transport error: {exc}")
        return {
            "md_with_placeholders": merged_md,
            "image_specs": [],
        }

    image_specs = [img.model_dump() for img in image_plan.images]
    candidate_md = image_plan.md_with_placeholders.strip()
    if not image_plan_is_valid(merged_md, candidate_md):
        if image_specs:
            print("Image plan markdown was shortened; injecting placeholders into full markdown.")
            return {
                "md_with_placeholders": inject_placeholders_from_headings(merged_md, len(image_specs)),
                "image_specs": image_specs,
            }

        print("Image planning returned truncated markdown with no image specs; keeping full merged markdown.")
        return {
            "md_with_placeholders": merged_md,
            "image_specs": [],
        }

    return {
        "md_with_placeholders": candidate_md,
        "image_specs": image_specs,
    }

def generate_images(prompt:str)->str:
     """
    Returns raw image urls bytes generated by local llm.
  
    """
     url ="http://127.0.0.1:8000/generate"
     prompt_payload = {"prompt": prompt}
     response = requests.post(url, params=prompt_payload, timeout=120)
     if response.status_code == 200:
        return response.json().get("image_url", "")
     else:
        raise Exception(f"Image generation failed with status code {response.status_code}: {response.text}")
    
    
def generate_and_place_images(state: State) -> dict:
    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", [])

    if not image_specs:
        return {"final": md}

    for i, spec in enumerate(image_specs, start=1):
        prompt = spec["prompt"]

        img_url = generate_images(prompt)

        md = md.replace(
            f"[[IMAGE_{i}]]",
            f"![{spec.get('caption','diagram')}]({img_url})"
        )

    return {"final": md} 


reducer_graph=StateGraph(State)
reducer_graph.add_node('merge_content',merge_content)
reducer_graph.add_node('decide_images',decide_images)
reducer_graph.add_node('generate_and_place_images',generate_and_place_images)
reducer_graph.add_edge(START, 'merge_content')
reducer_graph.add_edge('merge_content', 'decide_images')
reducer_graph.add_edge('decide_images', 'generate_and_place_images')
reducer_graph.add_edge('generate_and_place_images', END)
reducer_subgraph=reducer_graph.compile()

from pathlib import Path
import re

def reducer(state: State) -> dict:
    final_md = (state.get("final") or "").strip()

    if not final_md:
        title = state["plan"].blog_title

        # Worker returns (section_id, markdown) tuples; sort for stable section order.
        sections = state.get("sections", []) or []
        if sections and isinstance(sections[0], tuple):
            ordered_sections = [md for _, md in sorted(sections, key=lambda x: x[0])]
        else:
            ordered_sections = [str(s) for s in sections]

        body = "\n\n".join(ordered_sections).strip()
        final_md = f"# {title}\n\n{body}"

    final_md = f"{final_md.rstrip()}\n"

    # Save into blog_writing_agent/ when notebook is run from workspace root.
    base_dir = Path.cwd()
    if (base_dir / "blog_writing_agent").exists():
        base_dir = base_dir / "blog_writing_agent"

    safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", state["plan"].blog_title.lower()).strip("_")
    if not safe_title:
        safe_title = "blog_post"

    out_path = base_dir / f"{safe_title}.md"
    out_path.write_text(final_md, encoding="utf-8")
    print(f"Saved markdown file: {out_path.resolve()}")

    return {"final": final_md}

g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer_subgraph", reducer_subgraph)  # use the reducer subgraph here
g.add_node("reducer", reducer)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer_subgraph")

g.add_edge("reducer_subgraph", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app