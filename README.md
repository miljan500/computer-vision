# Računarski vid (Computer Vision)

Ovaj repozitorijum sadrži laboratorijske vežbe iz predmeta **Računarski vid**.
Svaka laboratorijska vežba organizovana je u zasebnom direktorijumu koji sadrži implementaciju, izvorni kod i potrebne resurse.
Cilj repozitorijuma je praktično upoznavanje sa osnovnim konceptima, metodama i tehnikama računarskog vida i obrade digitalnih slika.

## Korišćene tehnologije

- Python
- NumPy
- OpenCV
- Matplotlib

## Lab1
Zadatak je ukloniti periodični šum sa slike pomoću **Furijeove transformacije**, pronalaženjem i eliminisanjem karakterističnih svetlih tačaka u amplitudnom spektru, a zatim inverznom transformacijom rekonstruisati filtriranu sliku.
<img width="1428" height="906" alt="image" src="https://github.com/user-attachments/assets/172f637b-f52a-4876-b3e6-d15e7ebc4513" />

## Lab2
Zadatak je implementirati Comic filter koji fotografiju pretvara u stilizovanu sliku nalik stripu, primenom **Gausovog** i **medijanog filtriranja**, **Canny detekcije ivica**, podebljavanja i bojenja ivica u crno, kao i kvantizacije boja na osam nivoa.
<img width="1197" height="449" alt="image" src="https://github.com/user-attachments/assets/3f06bdd7-7129-4df8-8446-a68d21a53627" />

## Lab3
Zadatak je spojiti tri delimično preklopljene fotografije. Za pronalaženje i uparivanje karakterističnih tačaka koristi se **SIFT detektor**, dok se **homografska matrica** određuje pomoću **RANSAC** algoritma (**findHomography**). Dobijena homografija koristi se za perspektivnu transformaciju slika (**warpPerspective**) i njihovo konačno spajanje u panoramu.
<img width="1900" height="964" alt="image" src="https://github.com/user-attachments/assets/50808abf-b5dc-47f1-a437-b5568a252090" />
