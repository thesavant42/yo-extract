"""
Extract Yoda's dialogue using LLM-based context analysis.

Workflow:
1. Find all lines containing "yoda" (case-insensitive)
2. Extract ±15 line context window around each mention
3. Use LLM to classify:
   - Is this Dialogue?
        - If not, skip it, we do not care.
        - If yes, who spoke it?
4. Extract just the dialogue text for YODA_DIALOGUE instances
"""

import json
from pathlib import Path
from collections import defaultdict
import logging
from datetime import datetime
from pydantic import BaseModel
from ollama import chat

# ANSI color codes
class Color:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

# Setup logging
log_file = f'yoda_extraction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

class DialogueClassification(BaseModel):
    is_dialogue: bool
    speaker: str | None  # "YODA", "OTHER", or null
    dialogue_text: str | None
    reasoning: str

def get_context_window(lines, index, window_size=15):
    """Get lines before, current, and after for context."""
    start = max(0, index - window_size)
    end = min(len(lines), index + window_size + 1)
    
    before = lines[start:index]
    current = lines[index]
    after = lines[index+1:end]
    
    return before, current, after

def classify_with_llm(before_lines, current_line, after_lines):
    """
    Use local Ollama model to classify whether this is Yoda's dialogue.
    Returns: (category, dialogue_text, reasoning)
    """
    
    # Build context block
    context = "\n".join(before_lines + [f">>> {current_line}"] + after_lines)
    
    prompt = f"""Look at the line marked with >>> below:

{context}

Question: Does the marked line (>>> only) contain character dialogue spoken by Yoda?

CRITICAL: Answer **ONLY** about the marked line itself. Ignore the surrounding context lines.

If the sentence **IS NOT** dialogue, the speaker is **NULL**, **UNLESS** the line of dialogue follows a character description is attributed to that character unless another speaker is indicated.

If the sentence **IS** dialogue spoken by **A** character, **AND** that character **NOT** Yoda, the SPEAKER is therefore OTHER. Skip it and do not log it.

If the sentence **IS** dialogue spoken by **A** character, **AND** that character **IS** Yoda, **log the entire line of spoken dialogue.**

Return as JSON with these fields:
- is_dialogue (boolean)
- speaker (string: "YODA", "OTHER", or null)
- dialogue_text (string or null)
- reasoning (string)"""

    try:
        response = chat(
            model='gpt-oss:120b-cloud',
            messages=[{'role': 'user', 'content': prompt}],
            format=DialogueClassification.model_json_schema(),
            options={'temperature': 0}
        )
        
        # Strip markdown code blocks if present
        content = response.message.content.strip()
        if content.startswith('```'):
            # Remove ```json and ``` markers
            lines = content.split('\n')
            content = '\n'.join(lines[1:-1]) if len(lines) > 2 else content
        
        # Parse and validate response
        result = DialogueClassification.model_validate_json(content)
        
        # Map to category
        if result.is_dialogue and result.speaker == 'YODA':
            category = 'YODA_DIALOGUE'
        elif result.is_dialogue:
            category = 'OTHER_DIALOGUE'
        else:
            category = 'NARRATION'
        
        return category, result.dialogue_text, result.reasoning
        
    except Exception as e:
        logging.error(f"Error with LLM: {e}")
        return "UNCLEAR", None, f"Error: {e}"

def process_chapter(chapter_file):
    """Process a single chapter file."""
    
    with open(chapter_file, 'r', encoding='utf-8') as f:
        lines = [line.rstrip('\n') for line in f]
    
    results = []
    
    # Find all lines containing "yoda"
    for i, line in enumerate(lines):
        if 'yoda' in line.lower():
            before, current, after = get_context_window(lines, i, window_size=15)
            
            # Timestamp header
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
            logging.info(f"{Color.CYAN}---------")
            logging.info(timestamp)
            logging.info(f"---------{Color.RESET}")
            logging.info("")
            
            # Analyze
            logging.info(f"{Color.BLUE}[?] Analyzing line {i+1}: >>> {current}{Color.RESET}")
            category, dialogue_text, reasoning = classify_with_llm(before, current, after)
            
            # Prediction
            if category == 'YODA_DIALOGUE':
                logging.info(f"{Color.GREEN}{Color.BOLD}[+] PREDICTION: {category}!{Color.RESET}")
            elif category == 'NARRATION':
                logging.info(f"{Color.YELLOW}[-] PREDICTION: {category}{Color.RESET}")
            else:
                logging.info(f"{Color.CYAN}[*] PREDICTION: {category}{Color.RESET}")
            
            # Extracted quotation
            if dialogue_text:
                logging.info(f"{Color.GREEN}[+] EXTRACTED QUOTATION: \"{dialogue_text}\"{Color.RESET}")
            
            # Reasoning (format with bullets)
            logging.info(f"{Color.BLUE}[?] REASONING:{Color.RESET}")
            for line in reasoning.split('. '):
                if line.strip():
                    logging.info(f"    - {line.strip()}")
            logging.info("")
            
            results.append({
                'line_number': i + 1,
                'line_text': current,
                'category': category,
                'dialogue_text': dialogue_text,
                'reasoning': reasoning,
                'context_before': before,
                'context_after': after
            })
    
    return results

def main():
    # Process all chapters
    chapters_dir = Path('processed_chapters')
    all_results = {}
    stats = defaultdict(lambda: defaultdict(int))
    
    for chapter_file in sorted(chapters_dir.glob('*.md')):
        chapter_name = chapter_file.stem
        logging.info(f"\n{Color.BOLD}{Color.GREEN}[!] Processing {chapter_name}{Color.RESET}")
        logging.info("")
        
        results = process_chapter(chapter_file)
        all_results[chapter_name] = results
        
        # Update stats
        for result in results:
            stats[chapter_name][result['category']] += 1
        
        logging.info(f"  Found {len(results)} Yoda mentions")
        for category, count in stats[chapter_name].items():
            logging.info(f"    {category}: {count}")
    
    # Save results
    output_dir = Path('yoda_analysis_llm')
    output_dir.mkdir(exist_ok=True)
    
    # Save complete results
    with open(output_dir / 'yoda_mentions_complete.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # Save just Yoda's dialogue
    yoda_dialogue = {}
    for chapter, mentions in all_results.items():
        yoda_dialogue[chapter] = [
            {
                'line_number': m['line_number'],
                'dialogue_text': m['dialogue_text'],
                'full_line': m['line_text'],
                'reasoning': m['reasoning']
            }
            for m in mentions if m['category'] == 'YODA_DIALOGUE'
        ]
    
    with open(output_dir / 'yoda_dialogue_only.json', 'w', encoding='utf-8') as f:
        json.dump(yoda_dialogue, f, indent=2, ensure_ascii=False)
    
    # Extract pure dialogue corpus
    corpus = []
    for chapter, dialogues in yoda_dialogue.items():
        for d in dialogues:
            if d['dialogue_text']:
                corpus.append(d['dialogue_text'])
    
    with open(output_dir / 'yoda_corpus.txt', 'w', encoding='utf-8') as f:
        for line in corpus:
            f.write(line + '\n')
    
    # Print summary
    logging.info("---")
    logging.info("\n" + "="*60)
    logging.info("SUMMARY")
    logging.info("="*60)
    
    total_stats = defaultdict(int)
    for chapter_stats in stats.values():
        for category, count in chapter_stats.items():
            total_stats[category] += count
    
    logging.info(f"\nTotal mentions: {sum(total_stats.values())}")
    for category, count in sorted(total_stats.items()):
        logging.info(f"  {category}: {count}")
    
    logging.info(f"\nYoda dialogue lines extracted: {len(corpus)}")
    logging.info(f"\nResults saved to {output_dir}/")
    logging.info(f"Log saved to {log_file}")

if __name__ == '__main__':
    main()
