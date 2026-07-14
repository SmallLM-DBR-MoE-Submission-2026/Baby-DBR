import json
from wordfreq import top_n_list
import nltk
from nltk.corpus import wordnet as wn

def is_concrete(word: str) -> bool:
    synsets = wn.synsets(word, pos=wn.NOUN)
    if not synsets: return False
    
    physical_entity = wn.synset('physical_entity.n.01')
    for path in synsets[0].hypernym_paths():
        if physical_entity in path: return True
    return False

to_check = [
    "shit", "fuck", "fucking", "ass", "dick",
    "sex", "hell", "die",
    "drug", "drugs", "alcohol", "drunk", "wine", "beer",
    "gun", "guns", "weapons", "bomb", "shoot", "criminal", "prison", "jail"
]

to_check2 = [
    "john", "david", "james", "george", "paul", "jesus", "smith", "peter", "robert", "thomas", "tom", "louis", "mike", "mary", "charles", "frank", "martin", "jones",
    "lee", "johnson", "scott", "dick", "ben", "ray", "taylor", "sam", "daniel", "don", "jackson", "adam", "andrew", "clinton", "trump", "williams", "max"
]

to_check3 = [
    "london", "america", "england", "china", "washington", "australia", "europe", "india",
    "russian", "california", "canada", "german", "france", "russia", "africa", "indian",
    "germany", "japan", "texas", "chicago", "paris", "japanese", "usa", "israel", "florida",
    "mexico", "britain", "canadian", "asian", "boston", "ireland", "italian", "italy",
    "jersey", "ohio", "virginia", "wales", "pacific", "spain", "brazil", "iran", "scotland",
    "american", "south", "north", "european", "western", "australian", "african", 
    "asian", "americans", "asia", "korea", "christian", "holy", "muslim"
]

to_check4 = [
  "was",
  "have",
  "can",
  "has",
  "more",
  "there",
  "see",
  "back",
  "well",
  "here",
  "still",
  "great",
  "same",
  "come",
  "must",
  "small",
  "working",
  "nice",
  "comes",
  "low",
  "simple",
  "super",
  "permanent",
]

to_check5 = [
    "down", "left", "top", "read", "tell", "call", "white", "side", "open", 
    "young", "short", "behind", "west", "works", "front", "outside", "main", 
    "longer", "original", "cool", "round", "stand", "felt", "match", "forward", 
    "led", "lower", "natural", "born", "entire", "release", "cover", "crazy", 
    "daily", "modern", "safe", "ways", "straight", "married", "beat", "cross", 
    "extra", "quick", "heavy", "growing", "opening", "reach", "stupid", "active", 
    "dance", "direction", "calls", "sweet", "thus", "gay", "glad", "fell", "mobile", 
    "prior", "wearing", "begin", "bottom", "draw", "dude", "handle", "till", "tells", 
    "dear", "tough", "wake", "ends", "fly", "guide", "treat", "dry", "edge", "lovely", 
    "closer", "sides", "solid", "mix", "launch", "feed", "teach", "equal", "fake", 
    "quiet", "falls", "begins", "chosen", "spoke", "stands", "matches", "sees", 
    "empty", "load", "tips", "watch", "light", "miss", "picture", "paper",
]

to_check6 = [
    "state", "system", "states", "national", "general", "area", "president", 
    "local", "post", "major", "media", "current", "results", "position", "total", 
    "common", "personal", "center", "county", "private", "result", "areas", 
    "director", "source", "official", "federal", "central", "chief", "parts", 
    "systems", "professional", "risk", "district", "minister", "products", 
    "growth", "officer", "places", "response", "effect", "limited", "addition", 
    "anti", "pressure", "region", "leading", "manager", "scene", "leader", 
    "material", "nobody", "product", "regular", "secretary", "annual", "pro", 
    "independent", "master", "senior", "necessary", "patients", "overall", 
    "executive", "officers", "exchange", "religious", "partner", "solution", 
    "sources", "structure", "owner", "owners", "separate", "surface", "agent", 
    "employees", "individuals", "soul", "waste", "adult", "chairman", "edition", 
    "remains", "somebody", "users", "spirit", "customers", "materials", "produce", 
    "housing", "patient", "setting", "boss", "fellow", "technical", "youth", 
    "sites", "somewhere", "reaction", "assistant", "citizens", "classic", 
    "electric", "links", "pieces", "upper", "zone", "governor", "joint", "elements", 
    "republican", "soldiers", "attorney", "domestic", "native", "user", "ancient", 
    "officials", "transport", "device", "heads", "lawyer", "platform", "route", 
    "candidate", "developing", "facilities", "liberal", "sub", "residents", 
    "positions", "editor", "mayor", "minor", "assembly", "conservative", "customer", 
    "essential", "familiar", "humans", "medium", "facility", "territory", "threat", 
    "adults", "bond", "scenes", "senator", "academic", "chemical", "diet", 
    "favourite", "representative", "world", "human", "members", "energy", "site",
    "member", "middle", "stuff", "blood", "sir", "base", "mine", "piece", "cell",
    "cells", "christ",
]

def load_topic_list():
    nltk.download('wordnet', quiet=False)

    valid_nouns = [w for w in top_n_list('en', 5000) if len(w) >= 3 and w.isalpha() and is_concrete(w)][:700]
    print(f"Total valid nouns for topic list: {len(valid_nouns)}")

    def check_all_in_words(words):
        for word in words:
            if word not in valid_nouns:
                print(f"Word not found: {word}")

    check_all_in_words(to_check)
    check_all_in_words(to_check2)
    check_all_in_words(to_check3)
    check_all_in_words(to_check4)
    check_all_in_words(to_check5)
    check_all_in_words(to_check6)

    filtered = [w for w in valid_nouns if w not in to_check and w not in to_check2 and w not in to_check3 and w not in to_check4 and w not in to_check5 and w not in to_check6]
    print(f"Total filtered nouns for topic list: {len(filtered)}")

    print("Filtered topic list:")
    print(json.dumps(filtered, indent=2))

    return filtered