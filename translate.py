import concurrent.futures
import os
import requests

class EasyGoogleTranslate:
    def __init__(self, source_language='auto', target_language='tr', timeout=5):
        self.source_language = source_language
        self.target_language = target_language
        self.timeout = timeout

    def make_request(self, target_language, source_language, text, timeout):
        # Google's mobile page now returns a captcha, so scrape-based translation fails.
        source = "en" if source_language == "auto" else source_language
        response = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": text, "langpair": f"{source}|{target_language}"},
            timeout=timeout,
        )
        response.raise_for_status()
        translated = response.json().get("responseData", {}).get("translatedText")
        if not translated:
            raise RuntimeError("Translation service returned no text.")
        return translated

    def translate(self, text, target_language='', source_language='', timeout=''):
        if not target_language:
            target_language = self.target_language
        if not source_language:
            source_language = self.source_language
        if not timeout:
            timeout = self.timeout
        if len(text) > 5000:
            print('\nError: It can only detect 5000 characters at once. (%d characters found.)'%(len(text)))
            exit(0)    
        if type(target_language) is list:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = [executor.submit(self.make_request, target, source_language, text, timeout) for target in target_language]
                return_value = [f.result() for f in futures]
                return return_value
        return self.make_request(target_language, source_language, text, timeout)

    def translate_file(self, file_path, target_language='', source_language='', timeout=''):
        if not os.path.isfile(file_path):
            print('\nError: The file or path is incorrect.')
            exit(0)
        f = open(file_path)
        text = self.translate(f.read(), target_language, source_language, timeout)
        f.close()
        return text
    
def caption_translate(source,target,caption):
    translator = EasyGoogleTranslate(source_language=source,target_language=target,timeout=10)
    result = translator.translate(caption)
    return result
