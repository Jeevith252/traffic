from fast_alpr import ALPR

alpr = ALPR()

results = alpr.predict("assets/test_image.png")
print(results)