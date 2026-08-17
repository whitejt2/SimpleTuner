# Sapiens2 1B एंकर

Sapiens2 एंकर PEFT प्रशिक्षण में वैकल्पिक मानव-संरचना supervision जोड़ते हैं। Identity के लिए `facebook/sapiens2-pretrain-1b` और dense tasks के लिए आधिकारिक 1B pose, seg, normal, pointmap तथा matting मॉडल उपयोग होते हैं।

हर आठ पूरे optimizer steps पर निश्चित क्रम में एक dense task चलता है। Identity से टकराव होने पर identity पहले चलता है और dense event बिना खोए अगले step तक टलता है। queue state checkpoint में सुरक्षित रहती है।

प्रशिक्षण से पहले preflight सहेजे गए resize/crop को ठीक से दोहराता है, एक समय में एक image lazy-load करता है और केवल एक teacher resident रखता है। targets checksum सहित atomic Safetensors हैं; निजी paths केवल hash के रूप में रहते हैं। default model cache `~/.cache/huggingface/hub` और target cache `~/.cache/simpletuner/sapiens2_dense` है।

Dense anchoring चालू करने पर versioned `.dense-anchor-v1.pt` VAE-cache namespace अपने आप उपयोग होता है। पुराने latents बदले नहीं जाते; aligned latents एक बार बनकर आगे reuse होते हैं।

16 GB GPU पर TAE और `keep_loaded=false` रखें। interruption के बाद पूर्ण targets पुनः उपयोग होते हैं और केवल missing/corrupt entries बनती हैं। asset, metrics और recovery के लिए [मुख्य guide](SAPIENS2_ANCHORS.md) देखें।
