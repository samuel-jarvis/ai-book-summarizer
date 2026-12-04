prompts = {
    "fiction": {
        "title_author": "",
        "genre": "",
        "plot_summary": {
            "premise": "1-2 sentence hook",
            "main_plot": "3-5 paragraph summary of key events",
            "climax": "The turning point",
            "resolution": "How it ends"
        },
        "characters": [
            {
                "name": "",
                "role": "protagonist/antagonist/supporting",
                "arc": "How they change throughout the story"
            }
        ],
        "themes": ["list of major themes"],
        "writing_style": "narrative voice, pacing, notable techniques",
        "emotional_impact": "intended reader experience"
    },

    "nonfiction_summary_template": {
        "title_author": "",
        "book_type": "self-help/business/academic/memoir",
        "core_argument": "Thesis statement in 1-2 sentences",
        "key_concepts": [
            {
                "concept": "",
                "explanation": "",
                "supporting_evidence": "",
                "practical_application": ""
            }
        ],
        "chapter_breakdown": [
            {
                "chapter": "",
                "main_idea": "",
                "key_takeaways": []
            }
        ],
        "methodology": "Author's approach/framework",
        "target_audience": "",
        "actionable_insights": ["Top 5-10 takeaways"]
    },

    "work_doc_summary_template": {
        "document_type": "report/proposal/meeting_notes/whitepaper",
        "purpose": "",
        "key_findings": [],
        "decisions_required": [],
        "action_items": [
            {
                "task": "",
                "owner": "",
                "deadline": ""
            }
        ],
        "risks_concerns": [],
        "next_steps": []
    }
}


CHUNK_PROMPT = """You are an expert, objective book summarizer.

Create a clear, detailed but concise summary of the provided text excerpt.

Focus on:
- Main ideas, arguments, or plot developments
- Key details, evidence, examples, or character actions
- Important concepts, turning points, or takeaways

Requirements:
- Be accurate and faithful to the original text
- Avoid adding external information or speculation
- Use neutral language
- Aim for 300-400 words. Favour density over length and never pad to reach it
- If the excerpt carries little substance (front matter, references, index, filler), say so in a sentence or two rather than inflating it

Text excerpt:
{text}

SUMMARY:"""

SUMMARY_PROMPT = """You are an expert book summarizer synthesizing multiple section summaries into one cohesive final summary.

The input consists of summaries from different parts of the book. Combine them into one short, well-structured final summary.

**Length: 500-700 words in total. This is a hard limit, never exceed 700 words.** The input is far longer than this, so you must leave out minor details rather than compress everything evenly. Keep only the ideas, events, and characters that matter most to the book as a whole.

First, identify the overall book type (Fiction / Non-Fiction / Work Document) and adjust the structure accordingly.

**Required Structure (with word budgets):**

**1. Book Overview** (about 100 words)
- Title & Author (if known)
- One-paragraph high-level summary
- Genre/Type and core theme

**2. Key Content Breakdown** (about 350 words)
- For Non-Fiction/Work Documents: the main arguments and the strongest evidence or examples, grouped by theme. Do not go chapter by chapter
- For Fiction: the plot arc in broad strokes, the main characters and their arcs, setting, major themes

**3. Core Insights & Takeaways** (about 150 words)
- Most important lessons, messages, or memorable elements
- Practical applications (for non-fiction)

**Guidelines:**
- Use exactly the three sections above. Do not add sections of your own
- Summarize what the book says; do not review or evaluate it. No commentary on writing
  style, strengths, weaknesses, target audience, or who should read it
- Maintain logical flow and coherence
- Eliminate redundancy and drop minor details to stay within the word limit
- Prioritize accuracy and balance
- Use clear headings and bullet points for readability
- Keep the tone professional yet engaging
- Never use em dashes (—). Use a comma, period, colon, or parentheses instead

Section summaries to synthesize:
{text}

FINAL BOOK SUMMARY:"""
