export const MAX_FILE_SIZE = 10 * 1024 * 1024
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png']

export function validateUpload(file) {
  if (!file) return 'Choose an image to continue.'
  if (!ACCEPTED_TYPES.includes(file.type)) return 'Unsupported file type. Upload a JPG, JPEG, or PNG image.'
  if (file.size > MAX_FILE_SIZE) return 'Image is too large. Maximum upload size is 10 MB.'
  return null
}
