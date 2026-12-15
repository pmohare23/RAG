from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyMuPDFLoader


def load_documents(data_dir: str = "data"):
    dir_loader=DirectoryLoader(data_dir,
                               glob='**/*.txt',
                               loader_cls=TextLoader,
                               loader_kwargs={'encoding':'utf-8'},
                               show_progress=True)
    document=dir_loader.load()

    dir_loader=DirectoryLoader(data_dir,
                               glob='**/*.pdf',
                               loader_cls=PyMuPDFLoader,
                               show_progress=True)
    pdf_document=dir_loader.load()

    documents=document+pdf_document
    return documents
