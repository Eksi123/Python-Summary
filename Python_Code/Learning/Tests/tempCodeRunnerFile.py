import sys

string = input()

string1 = ''
for letter in string:
    if letter in {'a','e','i','o','u'}:
        string1 += letter.upper()
    elif letter.isupper() and letter not in {'A','E','I','O','U'}:
        string1 += letter.lower()
    else:
        string1 += letter
print(string1)