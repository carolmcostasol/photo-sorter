import streamlit as st
from pathlib import Path

from core import (
        add_photo,
        clean_name,
        list_people,
        load_known_people,
        new_run_dir,
        sort_photo,
        zip_folder,
        get_email,
        is_valid_email,
        save_email,
        send_photos,
)

st.title("Photo Sorter")
st.header("Add a person")

raw_name = st.text_input("Full name (first and last)")
uploaded = st.file_uploader(
        "Photos of this person (one face per photo)",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        accept_multiple_files=True,
)

raw_email = st.text_input("Email (optional, so they can receive their photos)")
consent = st.checkbox("This person agreed to receive their photos by email")

if st.button("Add person"):
        name = clean_name(raw_name)
        if not name:
                st.error("Please enter a name.")
        elif not uploaded:
                st.error("Please upload at least one photo.")
        elif raw_email and not is_valid_email(raw_email):
                st.error("That email address doesn't look right.")
        elif raw_email and not consent:
                st.error("Please confirm the person agreed to receive emails.")
        else:
                saved = 0
                for file in uploaded:
                        ok, message = add_photo(name, file.name, file.getvalue())
                        if ok:
                                saved += 1
                        else:
                                st.warning(f"{file.name}: {message}")
                if saved:
                        if raw_email:
                                save_email(name, raw_email)
                        st.success(f"Added {saved} photo(s) for {name}.")

st.header("People added so far")
for person, count in list_people().items():
        suffix = " (email on file)" if get_email(person) else ""
        st.write(f"{person}: {count} photo(s){suffix}")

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
                        st.session_state["run_dir"] = str(run_dir)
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
        st.subheader("Send by email")
        st.caption("Look through each folder first. A wrong match would send a photo to the wrong person.")
        run_dir = Path(st.session_state["run_dir"])
        recipients = [name for name in st.session_state["results"] if get_email(name)]
        if not recipients:
                st.write("No one in this run has an email address on file.")
        for name in recipients:
                if st.button(f"Email {name}'s photos to {get_email(name)}", key=f"send_{name}"):
                        ok, message = send_photos(name, run_dir / name)
                        if ok:
                                st.success(message)
                        else:
                                st.error(message)
