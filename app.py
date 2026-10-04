import streamlit as st

from core import add_photo, clean_name, list_people

st.title("Photo Sorter")
st.header("Add a person")

raw_name = st.text_input("Full name (first and last)")
uploaded = st.file_uploader(
	"Photos of this person (one face per photo)",
	type=["jpg","jpeg","png"],
	accept_multiple_files=True,
)

if st.button("Add person"):
	name = clean_name(raw_name)
	if not name:
		st.error("Please enter a name.")
	elif not uploaded:
		st.error("Please upload at least one photo.")
	else:
		saved = 0
		for file in uploaded:
			ok, message = add_photo(name, file.name, file.getvalue())
			if ok:
				saved += 1
			else:
				st.warning(f"{file.name}: {message}")
		if saved:
			st.success(f"Added {saved} photo(s) for {name}.")
st.header("People added so far")
for person, count in list_people().items():
	st.write(f"{person}: {count} photo(s)")
