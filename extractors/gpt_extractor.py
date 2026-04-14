"""
GPT-based Data Extraction Module

Uses OpenAI GPT models to extract structured fatigue data from text paragraphs.
Implements the approach described in the paper:
- Prompts include task instructions, examples, and text to process
- Output in JSON format
- Few-shot learning with 2-3 examples per paragraph
- Processing paragraphs one by one (due to 4096 token limit)

Reference: GPT-3.5 achieves F1 score of 88% for data extraction.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
from loguru import logger

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ─── Extraction Schema ───────────────────────────────────────────────────────
FATIGUE_DATA_SCHEMA = {
    "material": {
        "name": "string",
        "composition": "string",
        "condition": "string",
    },
    "testing_conditions": {
        "test_type": "string (e.g., tension-tension, rotating bending, axial)",
        "frequency": "number (Hz)",
        "r_ratio": "number",
        "temperature": "number (°C or K)",
        "environment": "string (e.g., air, vacuum, corrosive)",
        "waveform": "string (e.g., sinusoidal, triangular)",
    },
    "fatigue_data": {
        "data_type": "string (S-N, epsilon-N, da/dN-DeltaK)",
        "stress_amplitude": "number (MPa)",
        "strain_amplitude": "number",
        "cycles_to_failure": "number",
        "crack_growth_rate": "number (m/cycle)",
        "stress_intensity_range": "number (MPa√m)",
        "fatigue_limit": "number (MPa)",
        "run_out": "boolean",
    },
    "mechanical_properties": {
        "yield_strength": "number (MPa)",
        "tensile_strength": "number (MPa)",
        "elongation": "number (%)",
        "hardness": "string (value + unit)",
        "elastic_modulus": "number (GPa)",
    },
}


# ─── Few-Shot Examples ───────────────────────────────────────────────────────
FEW_SHOT_EXAMPLES = [
    {
        "input": "The fatigue tests were performed on Ti-6Al-4V specimens under fully reversed (R = -1) axial loading at a frequency of 20 Hz in laboratory air at room temperature. The fatigue limit was determined to be 480 MPa at 10^7 cycles.",
        "output": {
            "material": {
                "name": "Ti-6Al-4V",
                "composition": "Ti-6Al-4V",
                "condition": ""
            },
            "testing_conditions": {
                "test_type": "axial",
                "frequency": 20,
                "r_ratio": -1,
                "temperature": 25,
                "environment": "laboratory air",
                "waveform": ""
            },
            "fatigue_data": {
                "data_type": "S-N",
                "stress_amplitude": None,
                "strain_amplitude": None,
                "cycles_to_failure": 10000000,
                "crack_growth_rate": None,
                "stress_intensity_range": None,
                "fatigue_limit": 480,
                "run_out": True
            },
            "mechanical_properties": {}
        }
    },
    {
        "input": "Crack growth tests were conducted on compact tension specimens of 7075-T6 aluminum alloy. At R = 0.1, the threshold stress intensity factor range was ΔK_th = 3.2 MPa√m. The Paris law constants were C = 2.1×10^-11 and m = 3.2.",
        "output": {
            "material": {
                "name": "7075-T6",
                "composition": "Al-Zn-Mg-Cu",
                "condition": "T6"
            },
            "testing_conditions": {
                "test_type": "compact tension",
                "frequency": None,
                "r_ratio": 0.1,
                "temperature": None,
                "environment": "",
                "waveform": ""
            },
            "fatigue_data": {
                "data_type": "da/dN-DeltaK",
                "stress_amplitude": None,
                "strain_amplitude": None,
                "cycles_to_failure": None,
                "crack_growth_rate": None,
                "stress_intensity_range": 3.2,
                "fatigue_limit": None,
                "run_out": False
            },
            "mechanical_properties": {}
        }
    },
    {
        "input": "Low cycle fatigue tests were performed on annealed 316L stainless steel at strain amplitudes ranging from 0.3% to 1.5%. The yield strength was 260 MPa and the ultimate tensile strength was 580 MPa with 55% elongation.",
        "output": {
            "material": {
                "name": "316L stainless steel",
                "composition": "Fe-Cr-Ni-Mo",
                "condition": "annealed"
            },
            "testing_conditions": {
                "test_type": "low cycle fatigue",
                "frequency": None,
                "r_ratio": None,
                "temperature": None,
                "environment": "",
                "waveform": ""
            },
            "fatigue_data": {
                "data_type": "epsilon-N",
                "stress_amplitude": None,
                "strain_amplitude": "0.3-1.5%",
                "cycles_to_failure": None,
                "crack_growth_rate": None,
                "stress_intensity_range": None,
                "fatigue_limit": None,
                "run_out": False
            },
            "mechanical_properties": {
                "yield_strength": 260,
                "tensile_strength": 580,
                "elongation": 55,
                "hardness": "",
                "elastic_modulus": None
            }
        }
    }
]


class GPTDataExtractor:
    """
    Extracts structured fatigue data from text using OpenAI GPT models.
    
    Implements few-shot learning with 2-3 examples per prompt.
    Processes paragraphs one by one to stay within token limits.
    """

    def __init__(self, api_key: str = "", model: str = "gpt-3.5-turbo",
                 max_tokens: int = 4096, temperature: float = 0.0):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = None
        self.total_tokens_used = 0
        self.extraction_count = 0

        if HAS_OPENAI and api_key:
            self.client = OpenAI(api_key=api_key)
            logger.info(f"GPTDataExtractor initialized | model={model}")
        else:
            logger.warning("OpenAI client not initialized. Set OPENAI_API_KEY.")

    def _build_system_prompt(self) -> str:
        """Build the system prompt with task instructions."""
        schema_str = json.dumps(FATIGUE_DATA_SCHEMA, indent=2)
        return f"""You are a materials science expert specialized in fatigue data extraction.
Your task is to extract structured fatigue data from scientific text and return it in JSON format.

Follow this exact JSON schema for extraction:
{schema_str}

Rules:
1. Extract ONLY information explicitly stated in the text.
2. Use null for fields not mentioned in the text.
3. Convert all units to SI where possible (MPa for stress, m/cycle for crack growth rate).
4. If the text contains no relevant fatigue data, return {{"no_data": true}}.
5. Be precise with numerical values - do not round or estimate.
6. Return ONLY valid JSON, no explanations or markdown."""

    def _build_few_shot_messages(self) -> list:
        """Build few-shot example messages."""
        messages = []
        for example in FEW_SHOT_EXAMPLES:
            messages.append({
                "role": "user",
                "content": f"Extract fatigue data from this text:\n\n{example['input']}"
            })
            messages.append({
                "role": "assistant",
                "content": json.dumps(example["output"], indent=2)
            })
        return messages

    def extract(self, text: str) -> dict:
        """
        Extract structured data from a single text paragraph.
        
        Args:
            text: The text paragraph to extract data from.
            
        Returns:
            Dictionary with extracted structured data.
        """
        if not self.client:
            logger.warning("No OpenAI client. Returning rule-based extraction.")
            return self._extract_rule_based(text)

        messages = [{"role": "system", "content": self._build_system_prompt()}]
        messages.extend(self._build_few_shot_messages())
        messages.append({
            "role": "user",
            "content": f"Extract fatigue data from this text:\n\n{text}"
        })

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            result_text = response.choices[0].message.content.strip()
            
            # Track token usage
            if response.usage:
                self.total_tokens_used += response.usage.total_tokens
            self.extraction_count += 1

            # Parse JSON response
            result = json.loads(result_text)
            logger.debug(f"GPT extraction successful | tokens={response.usage.total_tokens if response.usage else 'N/A'}")
            return result

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse GPT response as JSON: {e}")
            return {"error": "invalid_json", "raw_response": result_text}
        except Exception as e:
            logger.error(f"GPT extraction failed: {e}")
            return {"error": str(e)}

    def extract_batch(self, paragraphs: list, delay: float = 1.0) -> list:
        """
        Extract data from multiple paragraphs sequentially.
        
        Args:
            paragraphs: List of text paragraphs.
            delay: Delay between API calls in seconds (rate limiting).
            
        Returns:
            List of extraction results.
        """
        results = []
        total = len(paragraphs)

        for i, para in enumerate(paragraphs, 1):
            logger.info(f"Processing paragraph {i}/{total}")
            result = self.extract(para)
            results.append({
                "paragraph_index": i,
                "input_text": para[:200] + "..." if len(para) > 200 else para,
                "extracted_data": result,
            })

            if i < total and delay > 0:
                time.sleep(delay)

        logger.info(
            f"Batch extraction complete | {total} paragraphs | "
            f"total_tokens={self.total_tokens_used}"
        )
        return results

    def _extract_rule_based(self, text: str) -> dict:
        """
        Fallback rule-based extraction using regex patterns.
        Used when GPT API is not available.
        """
        import re
        result = {
            "material": {"name": "", "composition": "", "condition": ""},
            "testing_conditions": {},
            "fatigue_data": {},
            "mechanical_properties": {},
        }

        # Extract R-ratio
        r_match = re.search(r'R\s*=\s*([+-]?\d*\.?\d+)', text)
        if r_match:
            result["testing_conditions"]["r_ratio"] = float(r_match.group(1))

        # Extract frequency
        freq_match = re.search(r'(\d+\.?\d*)\s*Hz', text)
        if freq_match:
            result["testing_conditions"]["frequency"] = float(freq_match.group(1))

        # Extract temperature
        temp_match = re.search(r'(\d+\.?\d*)\s*°?C', text)
        if temp_match:
            result["testing_conditions"]["temperature"] = float(temp_match.group(1))

        # Extract yield strength
        ys_match = re.search(r'yield\s*strength.*?(\d+\.?\d*)\s*MPa', text, re.I)
        if ys_match:
            result["mechanical_properties"]["yield_strength"] = float(ys_match.group(1))

        # Extract tensile strength
        ts_match = re.search(r'tensile\s*strength.*?(\d+\.?\d*)\s*MPa', text, re.I)
        if ts_match:
            result["mechanical_properties"]["tensile_strength"] = float(ts_match.group(1))

        # Extract fatigue limit
        fl_match = re.search(r'fatigue\s*limit.*?(\d+\.?\d*)\s*MPa', text, re.I)
        if fl_match:
            result["fatigue_data"]["fatigue_limit"] = float(fl_match.group(1))

        # Detect material names
        material_patterns = [
            r'(Ti-6Al-4V)', r'(\d{4}[- ]?T\d)', r'(316L?\s*stainless\s*steel)',
            r'(Inconel\s*\d+)', r'(IN\d+)', r'(Waspaloy)', r'(René\s*\d+)',
        ]
        for pattern in material_patterns:
            mat_match = re.search(pattern, text, re.I)
            if mat_match:
                result["material"]["name"] = mat_match.group(1).strip()
                break

        return result

    def save_results(self, results: list, output_path: str):
        """Save extraction results to JSON file."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Results saved to {output_path}")
