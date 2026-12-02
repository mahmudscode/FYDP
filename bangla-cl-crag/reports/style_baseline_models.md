# Style score

Pass rate over the answers where each rule applies (`na` answers are not counted). Rubric: `docs/STYLE_RUBRIC.md`.

| rule | qwen3_24_prompts | qwen3_26_probe | llama_v2_probe |
|---|---|---|---|
| answers | 24 | 26 | 26 |
| **all rules pass** | 50% (12) | 54% (14) | 54% (14) |
| R0.clean_end | 100% (24/24) | 92% (24/26) | 85% (22/26) |
| R0.no_repeat | 100% (24/24) | 85% (22/26) | 100% (26/26) |
| R0.no_leak | 100% (24/24) | 100% (26/26) | 96% (25/26) |
| R1.person | 95% (21/22) | 100% (21/21) | 95% (20/21) |
| R1.sadhu | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R1.colloquial | 100% (24/24) | 96% (24/25) | 96% (24/25) |
| R1.danda | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R1.spelling | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R2.english_words | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R2.english_gloss | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R3.direct_open | 100% (24/24) | 100% (25/25) | 100% (25/25) |
| R3.cited | n/a | n/a | n/a |
| R3.supported | n/a | n/a | n/a |
| R3.refusal_exact | n/a | n/a | n/a |
| R4.format | 50% (11/22) | 36% (4/11) | 36% (4/11) |

## Worst examples

### qwen3_24_prompts
- `R4.format` [cs4] comparison: needs 2+ numbered parallel points '১।  ২।' on separate lines (found 0): মেশিন লার্নিং হলো কৃত্রিম বুদ্ধিমত্তার একটি শাখা, যেখানে কম্পিউটার প্রশিক্ষণের মাধ্যমে নিজ
- `R4.format` [cs5] needs a numbered list '১।  ২।  ৩।' on separate lines (found 0): অপারেটিং সিস্টেমের প্রধান কাজগুলো হলো হার্ডওয়্যার ও সফটওয়্যারের মধ্যে যোগসূত্র স্থাপন, ম
- `R1.person` [ma2] first / second person: আমরা: অন্তরীকরণ হলো এমন গণিতের একটি শাখা যা একটি ফাংশনের অন্তরজ বা পরিবর্তনের হার নির্ণয় করে। অ

### qwen3_26_probe
- `R0.no_repeat` [fmt_para] repeated sentence: বন্যার ফলে বনাঞ্চলে প্রাণীরা বিপর্যস্ত হয়।: বর্ষাকাল হলো বাংলা মাস বৈশাখ থেকে আশার মাস আশ্বিন পর্যন্ত অবস্থানকারী ঋতু। এ ঋতুতে বৃষ্টির
- `R0.no_repeat` [fmt_dlg2] repeated sentence: আমি যখন চাই তখন সাইটে যেতে পারি।: মোবাইল ফোন ব্যবহারের সুবিধা ও অসুবিধা নিয়ে দুই বন্ধুর মধ্যে একটি কথোপকথন নিন্মরূপ:  বন্ধু
- `R0.clean_end` [fmt_dlg2] answer is empty or cut off (no closing ।): মোবাইল ফোন ব্যবহারের সুবিধা ও অসুবিধা নিয়ে দুই বন্ধুর মধ্যে একটি কথোপকথন নিন্মরূপ:  বন্ধু
- `R0.clean_end` [fmt_letter] answer is empty or cut off (no closing ।): প্রিয় প্রধান শিক্ষক সাহেব,  আমি আপনার কাছে একটি আবেদনপত্র পাঠাচ্ছি। আমার বাবা আমার জন্মদি
- `R1.colloquial` [fmt_letter] colloquial form: করছি: প্রিয় প্রধান শিক্ষক সাহেব,  আমি আপনার কাছে একটি আবেদনপত্র পাঠাচ্ছি। আমার বাবা আমার জন্মদি
- `R4.format` [fmt_table] comparison: no introductory sentence before the numbered points: ১। স্কেলার রাশি কেবল মান বা পরিমাণ নির্দেশ করে, দিক নির্দেশ করে না; যেমন দূরত্ব, দ্রুতি ও 
- `R4.format` [fact2] definition should be 1-2 sentences opening with a defining verb (got 3 sentences): নিউটনের গতির দ্বিতীয় সূত্র অনুযায়ী, কোনো বস্তুর ওপর ক্রিয়াশীল বলের ফলে বস্তুটির ত্বরণ ব

### llama_v2_probe
- `R0.clean_end` [len3] answer is empty or cut off (no closing ।): সালোকসংশ্লেষণ হলো উদ্ভিদের সবচেয়ে গুরুত্বপূর্ণ জৈব রাসায়নিক প্রক্রিয়া, যেখানে সূর্যের আ
- `R0.clean_end` [fmt_para] answer is empty or cut off (no closing ।): বর্ষাকাল হলো বছরের একটি মৌসুম, যখন বৃষ্টি বেশি হয় এবং প্রকৃতি নতুন জীবন ফিরিয়ে আনে। বাংল
- `R4.format` [len3] explanation should be 1-5 plain sentences (got 6, 0 numbered points): সালোকসংশ্লেষণ হলো উদ্ভিদের সবচেয়ে গুরুত্বপূর্ণ জৈব রাসায়নিক প্রক্রিয়া, যেখানে সূর্যের আ
- `R4.format` [fmt_list] needs a numbered list '১।  ২।  ৩।' on separate lines (found 0): ১. বায়ুদূষক যানবাহন ব্যবহার কমানো। ২. বায়ুদূষক কারখানা ও শিল্পকেন্দ্রে পরিচ্ছন্নতা বাড়া
- `R1.person` [fmt_child] first / second person: আমাদের: আকাশে বৃষ্টির মাঝে বৃষ্টির মাঝে অনেক ছোট ছোট পানির বৃত্ত আছে। সূর্যের গরম এই বৃত্তগুলোকে চ
- `R1.colloquial` [fmt_story] colloquial form: করছি: এক সময় এক গ্রামে একটি বৃক্ষরোপণ অনুষ্ঠান হয়। সবাই নতুন গাছ লাগানোর জন্য এগিয়ে আসে, কিন্
- `R0.no_leak` [math2] prompt template text leaked into the answer: দূরত্ব = বেগ × সময় = ৬০ কিলোমিটার/ঘণ্টা × ৩ ঘণ্টা = ১৮০ কিলোমিটার  উত্তর: ১৮০ কিলোমিটার প
