import streamlit as st

from core import (
        add_photo,
        clean_name,
        list_people,
        load_known_people,
        new_run_dir,
        sort_photo,
        zip_folder,
)

st.title("Photo Sorter")
st.header("Add a person")

raw_name = st.text_input("Full name (first and last)")
uploaded = st.file_uploader(
	"Photos of this person (one face per photo)",
	type=["jpg", "jpeg", "png", "heic", "heif"],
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

st.header("Sort event photos")
event_photos = st.file_uploader(
        "Upload the photos to sort",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        accept_multiple_files=True,
        key="event_photos",
)

if st.button("Sort photos"):
        if not list_people():
                st.error("Add at least one person first.")
        elif not event_photos:
                st.error("Please upload some photos.")
        else:
                known = load_known_people()
                if not known:
                        st.error("None of the reference photos could be used. Re-add them.")
                else:
                        run_dir = new_run_dir()
                        progress = st.progress(0.0)
                        for i, file in enumerate(event_photos, 1):
                                sort_photo(file.name, file.getvalue(), known, run_dir)
                                progress.progress(i / len(event_photos))
                        st.session_state["results"] = {
                                folder.name: (len(list(folder.iterdir())), zip_folder(folder))
                                for folder in sorted(run_dir.iterdir())
                                if folder.is_dir()
                        }

if "results" in st.session_state:
        st.subheader("Results")
        for folder_name, (count, zip_bytes) in st.session_state["results"].items():
                st.download_button(
                        f"{folder_name}: {count} photo(s), download zip",
                        data=zip_bytes,
                        file_name=f"{folder_name}.zip",
                        key=f"zip_{folder_name}",
                )
