# AI Educational Content Generator: Illustrated Micro Lessons from Text and Image Generative Models
CS 681 Generative AI — Course Project (KAU, 2026)
Authors: Mst. Farhana Afroz (2504250), Ebtihaj Mohammed Alnaqeb (2703009)

## What this is
A system that takes a computer-science topic and a learner level (Beginner / Intermediate) and generates an
illustrated micro-lesson (150–250 words + an SDXL illustration). It also contains a controlled experiment that
compares two prompting strategies on the same model:
- Prompt A — direct prompting
- Prompt B — structured pedagogical prompting (learning objectives, key terms, definition -> example -> summary)

## Contents
| Path | What it is |
|---|---|
| CS681_full_pipeline.ipynb | The complete pipeline (Google Colab). Run cells by their first line; never "Run all". |
| app/app.py | Streamlit demo app (Generate a lesson, Experiment browser, Results, How it works). |
| prompts/prompts.json | Frozen prompts and settings (v3, SHA-256 fingerprint) + change log; prompts_v1/v2.json = earlier freezes. |
| prompts/rubric.json | Frozen 1–5 human-rating rubric + change log. |
| data/topics.csv | 15 topics from MIT OCW 6.0001 (Fall 2016) with lecture mapping. |
| outputs/text/lessons.csv | 60 generated lessons (15 topics x 2 levels x 2 prompts) with exact prompts and model info. |
| outputs/text/concepts.csv | Extracted key concepts + visual scene per lesson. |
| outputs/images/ | 60 SDXL images (<topic>_<level>_<A|B>.png); outputs/images_log.csv = seeds and settings. |
| rating/ | Blinded rating sheets (text, image, fact-check) and the un-blinding key. |
| rating_retest/ | Test–retest sheets (10 lessons + 10 images). |
| results/ | Automatic scores, master results, Wilcoxon tests, report tables, charts, retest agreement. |
| logs/ | Environment records and generation errors. |

## Models and settings
- Text: gemini-3.5-flash-lite (Gemini API free tier), seed 42, model defaults. Concept extraction: same model, JSON mode.
- Images: stabilityai/stable-diffusion-xl-base-1.0, fp16, 30 steps, guidance 7.0, 1024x1024, fixed negative prompt,
  seed = 1000 + 10*topic_id + (0 Beginner / 1 Intermediate); A and B share the seed.
- CLIP Score: openai/clip-vit-large-patch14, 100 x max(cos, 0); main = image vs key concepts.
- Readability: textstat 0.7.13 Flesch–Kincaid grade on prose only.
- Statistics: paired Wilcoxon signed-rank (B vs A, same topic+level), Holm correction.

## How to reproduce
1. Copy the folder to Google Drive as MyDrive/CS681_Project/ and open CS681_full_pipeline.ipynb in Colab.
2. Add your own Gemini API key in Colab Secrets as GEMINI_API_KEY (never paste keys into the notebook).
3. Run START-UP. All outputs already exist, so generation cells skip finished items.
4. To regenerate: G1 (lessons) -> G2 (extraction) -> G3 (images, T4 GPU) -> M1 (FK) -> M2 (CLIP).
5. Analysis: A1 -> E1 (RT1/RT2 for the retest). Demo: APP1 -> APP2 (public link) -> APP3 (stop).
Note: Google does not guarantee identical outputs from the API even with a fixed seed.

## Not used in results
The pilot run (gemini-3.8-flash), practice rating sheets and two rating sheets with display bugs were kept in Drive as a
record but are not part of the results and are not included in this ZIP.

## AI assistance
Claude (Anthropic) was used as a coding and methodology assistant. All ratings and fact-checks were made by the authors.
